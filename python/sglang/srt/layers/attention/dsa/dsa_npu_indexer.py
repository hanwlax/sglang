from __future__ import annotations

from functools import lru_cache
import logging
from typing import List, NamedTuple, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_token_shard_layout import (
    cumulative,
    plan_dsa_token_shard,
)
from sglang.srt.layers.cp.utils import cp_gather_full_sequence_states
from sglang.srt.layers.dp_attention import attn_tp_all_gather_into_tensor
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_forward, get_parallel
from sglang.srt.utils import is_npu, print_info_once

if is_npu():
    import torch_npu

    from sglang.srt.hardware_backend.npu.utils import get_indexer_weight_stream

_use_ag_after_qlora = envs.SGLANG_USE_AG_AFTER_QLORA.get()
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _create_hadamard_128_cpu() -> torch.Tensor:
    matrix = [[1.0]]
    while len(matrix) < 128:
        matrix = [row + row for row in matrix] + [
            row + [-value for value in row] for row in matrix
        ]
    return torch.tensor(matrix, dtype=torch.bfloat16)


def create_npu_hadamard_128(head_dim: int, device) -> torch.Tensor:
    assert head_dim == 128
    # Match vllm-ascend SFA: BF16 matrix, normalized once on the pool's device.
    return (_create_hadamard_128_cpu().to(device=device) / (128**0.5)).contiguous()


def _quantize_npu_indexer_activation(x, hadamard, dst_type):
    assert x.dtype == torch.bfloat16 and x.shape[-1] == 128
    if x.numel() == 0:
        return (
            torch.empty_like(x, dtype=dst_type),
            torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device),
        )
    rotated = x @ hadamard
    quantized, scale = torch_npu.npu_dynamic_quant(
        rotated.reshape(-1, 128), dst_type=dst_type
    )
    return quantized.reshape(x.shape), scale.to(torch.float32).reshape(x.shape[:-1])


def plan_indexer_query_shard(
    prefix_lens: List[int], extend_lens: List[int], tp_size: int, tp_rank: int
):
    """One attention-TP rank's share of an extend batch's indexer queries.

    Returns ``(start, rows, num_real, cum_query_lens, key_lens)``.
    """
    plan = plan_dsa_token_shard(
        extend_lens,
        [p + e for p, e in zip(prefix_lens, extend_lens)],
        tp_size,
        tp_rank,
    )
    return (
        plan.local_start,
        plan.rows,
        max(0, plan.local_end - plan.local_start),
        cumulative(plan.query_lens),
        plan.key_lens,
    )


class _IndexerQueryShard(NamedTuple):
    """This rank's rows of an extend batch, and how to reassemble the top-k."""

    start: int
    rows: int
    num_real: int
    total: int
    tp_size: int
    actual_seq_lengths_q: torch.Tensor
    actual_seq_lengths_kv: torch.Tensor

    def take(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_real == self.rows:
            return x[self.start : self.start + self.rows]
        # Padding rows lie past actual_seq_lengths_q[-1]; gather() drops them.
        out = x.new_zeros((self.rows, *x.shape[1:]))
        out[: self.num_real] = x[self.start : self.start + self.num_real]
        return out

    def gather(self, topk_indices: torch.Tensor, num_tokens: int) -> torch.Tensor:
        """All-gather the per-rank top-k back to ``num_tokens`` rows."""
        out = topk_indices.new_empty((self.rows * self.tp_size, topk_indices.shape[-1]))
        attn_tp_all_gather_into_tensor(out, topk_indices.contiguous())
        return out[:num_tokens]


def _build_indexer_query_shard(
    forward_batch: ForwardBatch,
) -> Optional[_IndexerQueryShard]:
    parallel = get_parallel()
    prefix_lens = forward_batch.extend_prefix_lens_cpu
    extend_lens = forward_batch.extend_seq_lens_cpu
    if (
        parallel.attn_tp_size == 1
        or forward_batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED)
        or prefix_lens is None
        or extend_lens is None
        or sum(extend_lens) == 0
    ):
        return None
    start, rows, num_real, cum_query_lens, key_lens = plan_indexer_query_shard(
        prefix_lens, extend_lens, parallel.attn_tp_size, parallel.attn_tp_rank
    )
    # Every rank logs, so a grep counts ranks; /server_info cannot show it.
    print_info_once(
        "DSA indexer query sharding is active: prefill indexer queries split "
        f"across attn_tp_size={parallel.attn_tp_size}"
    )
    device = forward_batch.seq_lens.device
    return _IndexerQueryShard(
        start=start,
        rows=rows,
        num_real=num_real,
        total=sum(extend_lens),
        tp_size=parallel.attn_tp_size,
        actual_seq_lengths_q=torch.tensor(
            cum_query_lens, dtype=torch.int32, device=device
        ),
        actual_seq_lengths_kv=torch.tensor(key_lens, dtype=torch.int32, device=device),
    )


def _get_indexer_query_shard(
    forward_batch: ForwardBatch, num_tokens: int
) -> Optional[_IndexerQueryShard]:
    """The query shard for a prefill indexer call, or None to score every row.

    Every rank already holds the full index-K, so each scores 1/attn_tp_size of
    the queries and all-gathers the top-k: 15.97x less indexer work at 1M and
    tp16. Planned once per forward from inputs identical across the group, so
    all ranks take the collective or none do.
    """
    if get_attn_tp_context().input_scattered:
        # A scattered input is already sliced.
        print_info_once(
            "DSA indexer query sharding is off: the attention input "
            "is scattered across the TP group"
        )
        return None
    if not hasattr(forward_batch, "npu_indexer_query_shard"):
        forward_batch.npu_indexer_query_shard = _build_indexer_query_shard(
            forward_batch
        )
    shard = forward_batch.npu_indexer_query_shard
    if shard is None:
        return None
    # SGLang pads the width to a multiple of attn_tp_size; comparing against
    # total alone would disable sharding for 15 token counts in 16.
    padded = shard.rows * shard.tp_size
    if not shard.total <= num_tokens <= padded:
        print_info_once(
            "DSA indexer query sharding is off for this forward: "
            f"num_tokens={num_tokens} is outside [{shard.total}, {padded}]"
        )
        return None
    return shard


class DSANPUIndexerMixin:
    def _sort_lsa_history_positions(self, indices: torch.Tensor) -> torch.Tensor:
        # Leave the sink and sliding-window tokens in their prescribed order.
        # Padding must remain after the valid history indices.
        forced_width = self.num_init_tokens + self.num_local_tokens
        history = indices[..., forced_width:]
        if history.size(-1) == 0:
            return indices
        padding = torch.iinfo(indices.dtype).max
        sorted_history = history.masked_fill(history < 0, padding).sort(dim=-1).values
        sorted_history = sorted_history.masked_fill(sorted_history == padding, -1)
        return torch.cat((indices[..., :forced_width], sorted_history), dim=-1)

    def _forward_npu_lsa_v2(
        self, query, key, weights, q_ends, kv_lengths, block_table, forward_inputs,
    ) -> torch.Tensor:
        """Use native BF16/FP32 history scores and restore the mandatory LSA windows."""
        rescore = forward_inputs.get("lsa_v2_rescore", False)
        width = query.size(0) // q_ends.numel()
        exact_topk = forward_inputs.get("lsa_v2_exact_topk", 0)
        exact_device = (
            exact_topk > 0 and width <= 32 and query.is_contiguous() and key.is_contiguous()
            and key.size(1) == 128 and key.size(2) == 1
            and self.n_heads == 32 and self.head_dim == 128
        )
        topk = exact_topk if exact_device else 1280 if rescore else 1024
        cached = forward_inputs.get("lsa_v2_metadata")
        if (
            cached is None
            or cached[0] is not q_ends
            or cached[1] is not kv_lengths
            or cached[2] is not block_table
        ):
            op = torch.ops.longcat_qli_v2_probe
            lengths = kv_lengths.to(device=query.device, dtype=torch.int32)
            ends = q_ends.to(device=query.device, dtype=torch.int32)
            query_cumulative = torch.cat((ends.new_zeros(1), ends))
            history_lens = (lengths - self.num_local_tokens).clamp_min(width)
            if exact_device and q_ends.numel() <= 4 and forward_inputs.get("lsa_v2_device_metadata"):
                metadata = torch.ops.longcat_lsa_v2_exact.metadata(history_lens, width)
            else:
                metadata = op.metadata(
                    query_cumulative, history_lens, self.n_heads, key.size(2), self.head_dim,
                    width, block_table.size(1) * key.size(1), topk, 0, 3,
                )
            row = torch.arange(1, width + 1, dtype=torch.int32, device=query.device)
            visible = (lengths[:, None] - width + row).reshape(-1, 1)
            sink_count = visible.clamp_max(self.num_init_tokens)
            local_start = torch.maximum(visible - self.num_local_tokens, sink_count)
            forced_count = sink_count + visible - local_start
            columns = torch.arange(self.index_topk, dtype=torch.int32, device=query.device)
            history_len = self.index_topk - self.num_init_tokens - self.num_local_tokens
            history_cols = (columns[None, :] - forced_count).clamp(0, history_len - 1).long()
            window = torch.where(
                columns[None, :] < sink_count, columns[None, :],
                local_start + columns[None, :] - sink_count,
            )
            cached = (
                q_ends, kv_lengths, block_table, query_cumulative, history_lens, metadata,
                local_start, columns[None, :] < forced_count, history_cols, window,
                visible,
                columns[:topk], history_len,
                block_table.repeat_interleave(width, dim=0) if rescore else None,
            )
            forward_inputs["lsa_v2_metadata"] = cached

        (
            _, _, _, query_cumulative, history_lens, metadata, local_start,
            forced, history_cols, window, visible, order, history_len, request_pages,
        ) = cached
        weights = weights.float()
        sort_scores = forward_inputs["lsa_v2_sort_scores"]
        if exact_device:
            indices, values = torch.ops.longcat_lsa_v2_exact.forward(
                query, key, weights, query_cumulative, history_lens, block_table,
                metadata, width, topk,
            )
            if forward_inputs.get("lsa_v2_exact_restore"):
                return torch.ops.longcat_lsa_v2_exact.restore(indices, values, visible)
        else:
            indices, values = torch.ops.longcat_qli_v2_probe.forward(
                query, key, weights, weights, weights, query_cumulative, history_lens,
                block_table, metadata, width, topk, 0, 3, sort_scores and not rescore,
            )
        indices = indices.squeeze(1)
        valid = (indices >= self.num_init_tokens) & (indices < local_start)
        if rescore:
            page = key.size(1)
            tokens = indices.clamp_min(0).long()
            block = request_pages.gather(1, tokens // page).long()
            physical = block * page + tokens % page
            candidates = key.reshape(-1, self.head_dim).index_select(0, physical.flatten())
            candidates = candidates.reshape(query.size(0), topk, self.head_dim)
            dots = torch.ops.aten.bmm.dtype(query, candidates.transpose(1, 2), torch.float32)
            weighted = dots.relu() * weights.unsqueeze(-1)
            # Match the original AIV kernel's FP32 reduction tree. First add
            # the two 16-head groups, then add pairs at decreasing offsets.
            reduced = weighted[:, :16] + weighted[:, 16:]
            for half in (8, 4, 2, 1):
                reduced = reduced[:, :half] + reduced[:, half:]
            scores = reduced.squeeze(1)
        else:
            scores = values.squeeze(1).float()
        if sort_scores or rescore:
            scores = scores.masked_fill(~valid, float("-inf"))
            selected = scores.topk(history_len, dim=-1)
            missing = selected.values == float("-inf")
        else:
            selected = torch.where(valid, order, topk).topk(history_len, dim=-1, largest=False)
            missing = selected.values == topk
        history = indices.gather(1, selected.indices).masked_fill(missing, -1)
        return torch.where(forced, window, history.gather(1, history_cols))

    def _forward_npu_lsa_shortlist(
        self, query, key, weights, q_ends, kv_lengths, block_table, layer_id, pool,
    ) -> torch.Tensor:
        """Use FP8 to propose candidates, then rerank the shortlist with BF16 keys."""
        width = query.size(0) // q_ends.numel()
        forward_inputs = get_forward().npu_mla_forward_inputs
        cached = forward_inputs.get("lsa_shortlist_metadata") if forward_inputs is not None else None
        if (
            cached is None
            or cached[0] is not q_ends
            or cached[1] is not kv_lengths
            or cached[2] is not block_table
        ):
            history_len = self.index_topk - self.num_init_tokens - self.num_local_tokens
            lengths = kv_lengths.to(device=query.device, dtype=torch.int32)
            query_ends = q_ends.to(device=query.device, dtype=torch.int32)
            rows = torch.arange(1, width + 1, dtype=torch.int32, device=query.device)
            visible = (lengths[:, None] - width + rows).reshape(-1, 1)
            sink_count = visible.clamp_max(self.num_init_tokens)
            local_start = torch.maximum(visible - self.num_local_tokens, sink_count)
            forced_count = sink_count + visible - local_start
            columns = torch.arange(self.index_topk, dtype=torch.int32, device=query.device)[None, :]
            history_cols = (columns - forced_count).clamp(0, history_len - 1).long()
            window = torch.where(columns < sink_count, columns, local_start + columns - sink_count)
            cached = (
                q_ends, kv_lengths, block_table, query_ends,
                (lengths - self.num_local_tokens).clamp_min(width),
                block_table.repeat_interleave(width, dim=0),
                local_start, columns < forced_count, history_cols, window, history_len,
            )
            if forward_inputs is not None:
                forward_inputs["lsa_shortlist_metadata"] = cached
        (
            _, _, _, query_ends, vendor_lengths, request_pages,
            local_start, forced, history_cols, window, history_len,
        ) = cached

        q, q_scale = _quantize_npu_indexer_activation(
            query, pool.indexer_hadamard_128, torch.float8_e4m3fn
        )
        qkey, k_scale = pool.get_lsa_shortlist_buffers(layer_id)
        subset = torch_npu.npu_quant_lightning_indexer(
            query=q, key=qkey, weights=weights.to(torch.bfloat16),
            query_dequant_scale=q_scale, key_dequant_scale=k_scale,
            query_quant_mode=0, key_quant_mode=0,
            actual_seq_lengths_query=query_ends, actual_seq_lengths_key=vendor_lengths,
            block_table=block_table, layout_query="TND", layout_key="PA_BSND",
            sparse_count=pool.lsa_shortlist_size, sparse_mode=3,
        ).squeeze(1)
        valid = (subset >= self.num_init_tokens) & (subset < local_start)
        keep = pool.lsa_unreranked_prefix
        tokens = subset[:, keep:].clamp_min(0).long()
        page = pool.index_page_size
        blocks = request_pages.gather(1, tokens // page)
        slots = blocks.long() * page + tokens % page
        keys = key.reshape(-1, self.head_dim).index_select(0, slots.flatten())
        keys = keys.reshape(query.size(0), -1, self.head_dim)
        scores = torch.ops.aten.bmm.dtype(query, keys.transpose(1, 2), torch.float32)
        scores = (scores.relu() * weights.float().unsqueeze(-1)).sum(dim=1)
        if keep:
            priority = 1e7 - torch.arange(keep, dtype=torch.float32, device=query.device)
            scores = torch.cat((priority.expand(query.size(0), -1), scores), dim=-1)
        selection = scores.masked_fill(~valid, float("-inf")).topk(history_len, dim=-1)
        history = subset.gather(1, selection.indices).masked_fill(
            selection.values == float("-inf"), -1
        )
        return torch.where(forced, window, history.gather(1, history_cols))

    def _forward_npu_lsa_indexer(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        weights: torch.Tensor,
        actual_seq_lengths_q: torch.Tensor,
        actual_seq_lengths_kv: torch.Tensor,
        block_table: torch.Tensor,
    ) -> torch.Tensor:
        """Run the LongCat Sparse Attention (LSA) indexer."""
        if actual_seq_lengths_q.numel() == 0 or query.shape[0] == 0:
            return torch.full(
                (query.shape[0], self.index_topk),
                -1,
                dtype=torch.int32,
                device=query.device,
            )

        # Unlike torch_npu's indexer, the LSA operator takes leading-zero
        # INT64 cumulative lengths for BOTH Q and KV. KV includes cached tokens.
        forward_inputs = get_forward().npu_mla_forward_inputs
        canonical_order = forward_inputs is not None and forward_inputs.get("lsa_canonical_order", False)
        v2_indices = None
        if (
            forward_inputs is not None
            and forward_inputs.get("lsa_v2_sort_scores") is not None
            and self.num_init_tokens == 16
            and self.num_local_tokens == 1024
            and self.index_topk == 2048
            and self.n_heads == 32
            and query.shape[0] % actual_seq_lengths_q.numel() == 0
        ):
            v2_indices = self._forward_npu_lsa_v2(
                query, key, weights, actual_seq_lengths_q, actual_seq_lengths_kv,
                block_table, forward_inputs,
            )
            if not forward_inputs.get("lsa_v2_diagnostics"):
                return self._sort_lsa_history_positions(v2_indices) if canonical_order else v2_indices
        cached = forward_inputs.get("lsa_cumulative_lengths") if forward_inputs is not None else None
        if (
            cached is not None
            and cached[0] is actual_seq_lengths_q
            and cached[1] is actual_seq_lengths_kv
        ):
            q_cumulative, kv_cumulative = cached[2:]
        else:
            q_ends = actual_seq_lengths_q.to(device=query.device, dtype=torch.int64)
            kv_lengths = actual_seq_lengths_kv.to(device=query.device, dtype=torch.int64)
            zero = q_ends.new_zeros(1)
            q_cumulative = torch.cat((zero, q_ends))
            kv_cumulative = torch.cat((zero, kv_lengths.cumsum(0)))
            if forward_inputs is not None:
                forward_inputs["lsa_cumulative_lengths"] = (
                    actual_seq_lengths_q, actual_seq_lengths_kv, q_cumulative, kv_cumulative
                )
        indices, _ = torch.ops.npu.mlp_lightning_indexer(
            query,
            key,
            weights.float(),
            cur_seq_lengths_query=q_cumulative,
            cur_seq_lengths_key=kv_cumulative,
            block_table=block_table,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=self.index_topk,
            kv_block_len=1,
            q_block_len=1,
            init_num=self.num_init_tokens,
            local_num=self.num_local_tokens,
            sparse_mode=3,
            return_value=False,
        )

        # Share logical token indices with the next attention, like ordinary DSA.
        indices = indices.squeeze(1)
        if v2_indices is not None and get_parallel().attn_dp_rank == 0:
            baseline, candidate = indices.cpu(), v2_indices.cpu()
            same_order = (baseline == candidate).all(dim=1).sum().item()
            left = [set(row) for row in baseline.tolist()]
            right = [set(row) for row in candidate.tolist()]
            differences = [len(a - b) for a, b in zip(left, right)]
            logger.info(
                "LSA V2 diagnostic layer=%s rows=%d same_order=%d same_set=%d max_missing=%d q_ends=%s kv_lengths=%s",
                getattr(self, "layer_id", None), len(left), same_order,
                sum(diff == 0 for diff in differences), max(differences),
                actual_seq_lengths_q.cpu().tolist(), actual_seq_lengths_kv.cpu().tolist(),
            )
        return self._sort_lsa_history_positions(indices) if canonical_order else indices

    def forward_npu(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        input_on_attn_tp_slices: bool = False,
        dynamic_scale: torch.Tensor = None,
    ) -> torch.Tensor:
        # DSA prefill CP metadata is Ascend-local and is first consumed by this
        # indexer (before the attention backend's forward_extend), so prepare it
        # here rather than in the shared eager runner.
        attn_backend = get_attn_backend()
        if hasattr(attn_backend, "prepare_dsa_cp_metadata"):
            attn_backend.prepare_dsa_cp_metadata(forward_batch)
        if get_attn_backend().forward_metadata.seq_lens_cpu_int is None:
            actual_seq_lengths_kv = get_attn_backend().forward_metadata.seq_lens
        else:
            actual_seq_lengths_kv = get_attn_backend().forward_metadata.seq_lens_cpu_int
        is_prefill = (
            forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_draft_extend_v2()
            and not forward_batch.forward_mode.is_target_verify()
        )

        bs = q_lora.shape[0]

        # A rank that scores only its own rows projects only those: wq_b is
        # 25.2 MFLOP per token. k stays full width -- every rank writes the whole
        # index-K, which is what lets any of them score a subset. Neox only: the
        # other branch rotates q and k in one call. Prefill CP is excluded: its
        # indexer below knows nothing of this shard.
        uses_prefill_cp = (
            self.dsa_enable_prefill_cp and forward_batch.attn_cp_metadata is not None
        )
        shard = (
            _get_indexer_query_shard(forward_batch, bs)
            if is_prefill and not uses_prefill_cp
            else None
        )
        q_sliced_early = shard is not None and self.rotary_emb.is_neox_style
        if q_sliced_early:
            if dynamic_scale is not None:
                dynamic_scale = shard.take(dynamic_scale)
            q_lora = shard.take(q_lora)
            bs_q = shard.rows
        else:
            bs_q = bs

        if self.rotary_emb.is_neox_style:
            if not hasattr(forward_batch, "npu_indexer_sin_cos_cache"):
                cos_sin = self.rotary_emb.cos_sin_cache[positions]
                cos, sin = cos_sin.chunk(2, dim=-1)
                cos = cos.repeat(1, 2).view(-1, 1, 1, self.rope_head_dim)
                sin = sin.repeat(1, 2).view(-1, 1, 1, self.rope_head_dim)
                forward_batch.npu_indexer_sin_cos_cache = (sin, cos)
            else:
                sin, cos = forward_batch.npu_indexer_sin_cos_cache

            # q rotates on this rank's rows; k still needs every one of them.
            sin_q, cos_q = (
                (shard.take(sin), shard.take(cos)) if q_sliced_early else (sin, cos)
            )

            if self.alt_stream is not None:
                self.alt_stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(self.alt_stream):
                    q_lora = (
                        (q_lora, dynamic_scale) if dynamic_scale is not None else q_lora
                    )
                    q = self.wq_b(q_lora)[
                        0
                    ]  # [rows, 1536] @ [1536, 64 * 128] = [rows, 64 * 128]
                    q = q.view(bs_q, self.n_heads, self.head_dim)  # [rows, 64, 128]
                    q_pe, q_nope = torch.split(
                        q,
                        [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                        dim=-1,
                    )  # [rows, 64, 64 + 64]
                    q_pe = q_pe.view(bs_q, self.n_heads, 1, self.rope_head_dim)
                    q_pe = torch_npu.npu_rotary_mul(q_pe, cos_q, sin_q).view(
                        bs_q, self.n_heads, self.rope_head_dim
                    )  # [rows, n, d]
                    q = torch.cat([q_pe, q_nope], dim=-1)
                    q.record_stream(self.alt_stream)
                    q_rope_event = self.alt_stream.record_event()
            else:
                q_lora = (
                    (q_lora, dynamic_scale) if dynamic_scale is not None else q_lora
                )
                q = self.wq_b(q_lora)[
                    0
                ]  # [rows, 1536] @ [1536, 64 * 128] = [rows, 64 * 128]
                q = q.view(bs_q, self.n_heads, self.head_dim)  # [rows, 64, 128]
                q_pe, q_nope = torch.split(
                    q,
                    [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                    dim=-1,
                )  # [rows, 64, 64 + 64]
                q_pe = q_pe.view(bs_q, self.n_heads, 1, self.rope_head_dim)
                q_pe = torch_npu.npu_rotary_mul(q_pe, cos_q, sin_q).view(
                    bs_q, self.n_heads, self.rope_head_dim
                )  # [rows, n, d]
                q = torch.cat([q_pe, q_nope], dim=-1)

            if envs.SGLANG_NPU_USE_MULTI_STREAM.get():
                indexer_weight_stream = get_indexer_weight_stream()
                indexer_weight_stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(indexer_weight_stream):
                    x = x.view(-1, self.hidden_size)
                    weights = self.weights_proj(x.to(self.weights_proj.weight.dtype))[0]
                    weights.record_stream(indexer_weight_stream)
                    weights_event = indexer_weight_stream.record_event()
            else:
                x = x.view(-1, self.hidden_size)
                weights = self.weights_proj(x.to(self.weights_proj.weight.dtype))[0]

            k_proj = self.wk(x)[0]  # [b, s, 7168] @ [7168, 128] = [b, s, 128]
            k = self.k_norm(k_proj)
            if _use_ag_after_qlora and input_on_attn_tp_slices:
                k = scattered_to_tp_attn_full(k, forward_batch)
            k_pe, k_nope = torch.split(
                k,
                [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                dim=-1,
            )  # [bs, 64 + 64]

            k_pe = k_pe.view(-1, 1, 1, self.rope_head_dim)
            k_pe = torch.ops.npu.npu_rotary_mul(k_pe, cos, sin).view(
                bs, 1, self.rope_head_dim
            )  # [bs, 1, d]
            k = torch.cat([k_pe, k_nope.unsqueeze(1)], dim=-1)  # [bs, 1, 128]

        else:
            if envs.SGLANG_NPU_USE_MULTI_STREAM.get():
                indexer_weight_stream = get_indexer_weight_stream()
                indexer_weight_stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(indexer_weight_stream):
                    x = x.view(-1, self.hidden_size)
                    weights = self.weights_proj(x.to(self.weights_proj.weight.dtype))[0]
                    weights.record_stream(indexer_weight_stream)
                    weights_event = indexer_weight_stream.record_event()
            else:
                x = x.view(-1, self.hidden_size)
                weights = self.weights_proj(x.to(self.weights_proj.weight.dtype))[0]

            q_lora = (q_lora, dynamic_scale) if dynamic_scale is not None else q_lora
            q = self.wq_b(q_lora)[0]  # [bs, 1536] @ [1536, 64 * 128] = [bs, 64 * 128]
            q = q.view(bs, self.n_heads, self.head_dim)  # [bs, 64, 128]
            q_pe, q_nope = torch.split(
                q,
                [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                dim=-1,
            )  # [bs, 64, 64 + 64]

            k_proj = self.wk(x)[0]  # [b, s, 7168] @ [7168, 128] = [b, s, 128]
            k = self.k_norm(k_proj)
            k_pe, k_nope = torch.split(
                k,
                [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                dim=-1,
            )  # [bs, 64 + 64]

            k_pe = k_pe.unsqueeze(1)

            if layer_id == get_token_to_kv_pool().start_layer:
                self.rotary_emb.sin_cos_cache = (
                    self.rotary_emb.cos_sin_cache.index_select(0, positions)
                )

            q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe)
            k_pe = k_pe.squeeze(1)
            q = torch.cat([q_pe, q_nope], dim=-1)
            k = torch.cat([k_pe, k_nope], dim=-1)

        if (
            is_prefill
            and self.dsa_enable_prefill_cp
            and forward_batch.attn_cp_metadata is not None
        ):
            k = cp_gather_full_sequence_states(
                k.contiguous().view(-1, self.head_dim),
                forward_batch,
                torch.npu.current_stream(),
            )

        indexer_cache_loc = forward_batch.out_cache_loc
        parallel = get_parallel()
        if (
            parallel.dcp_enabled
            and parallel.attn_dcp_size > 1
            and not get_attn_backend().is_draft_worker
        ):
            indexer_cache_loc = (
                get_attn_backend().forward_metadata.dcp_origin_out_cache_loc
            )
            assert indexer_cache_loc is not None, (
                "NPU DSA+DCP requires allocator-global origin_out_cache_loc metadata"
            )
            assert indexer_cache_loc.shape[0] == positions.shape[0], (
                "NPU DSA+DCP origin_out_cache_loc metadata has an incompatible "
                f"length: {indexer_cache_loc.shape[0]} != {positions.shape[0]}"
            )
        pool = get_token_to_kv_pool()
        use_quant_indexer = pool.index_k_scale_buffer is not None
        if use_quant_indexer and (self.num_init_tokens or self.num_local_tokens):
            raise NotImplementedError(
                "NPU LSA does not support quantized indexer KV. "
                "Use --kv-cache-dtype bfloat16; INT8 model weights remain supported."
            )
        if use_quant_indexer:
            k, k_scale = _quantize_npu_indexer_activation(
                k, pool.indexer_hadamard_128, pool.dtype
            )
            pool.set_index_k_scale_buffer(layer_id, indexer_cache_loc, k_scale)
        pool.set_index_k_buffer(layer_id, indexer_cache_loc, k)
        use_shortlist = bool(getattr(pool, "lsa_shortlist_size", 0))
        if use_shortlist:
            qkey, qscale = _quantize_npu_indexer_activation(
                k, pool.indexer_hadamard_128, torch.float8_e4m3fn
            )
            pool.set_lsa_shortlist_buffers(layer_id, indexer_cache_loc, qkey, qscale)
        if is_prefill:
            if (
                self.dsa_enable_prefill_cp
                and forward_batch.attn_cp_metadata is not None
            ):
                # V2: local metadata already prepared by prepare_dsa_cp_metadata.
                actual_seq_lengths_q = (
                    get_attn_backend().forward_metadata.actual_seq_lengths_q
                )
                actual_seq_lengths_kv = (
                    get_attn_backend().forward_metadata.actual_seq_lengths_kv
                )
            else:
                actual_seq_lengths_kv = forward_batch.seq_lens
                actual_seq_lengths_q = forward_batch.extend_seq_lens.cumsum(dim=0)
        else:
            if get_attn_backend().forward_metadata.actual_seq_lengths_q is None:
                if (
                    forward_batch.forward_mode.is_draft_extend_v2()
                    or forward_batch.forward_mode.is_target_verify()
                ):
                    num_draft_tokens = get_attn_backend().speculative_num_draft_tokens
                    actual_seq_lengths_q = torch.arange(
                        num_draft_tokens,
                        num_draft_tokens + bs,
                        num_draft_tokens,
                        dtype=torch.int32,
                        device=k.device,
                    )
                else:
                    actual_seq_lengths_q = torch.tensor(
                        [1 + i * 1 for i in range(bs)],
                        dtype=torch.int32,
                        device=k.device,
                    )
            else:
                actual_seq_lengths_q = (
                    get_attn_backend().forward_metadata.actual_seq_lengths_q
                )

        past_key_states = get_token_to_kv_pool().get_index_k_buffer(layer_id)

        if self.rotary_emb.is_neox_style and self.alt_stream is not None:
            torch.npu.current_stream().wait_event(q_rope_event)
        if envs.SGLANG_NPU_USE_MULTI_STREAM.get():
            torch.npu.current_stream().wait_event(weights_event)
        if _use_ag_after_qlora and input_on_attn_tp_slices:
            weights = scattered_to_tp_attn_full(weights, forward_batch)
        block_table = get_attn_backend().forward_metadata.block_tables
        if self.num_init_tokens or self.num_local_tokens:
            if (
                use_shortlist
                and forward_batch.forward_mode.is_target_verify()
                and actual_seq_lengths_q.numel() > 0
                and q.shape[0] % actual_seq_lengths_q.numel() == 0
                and q.shape[0] >= 12 * actual_seq_lengths_q.numel()
                and self.index_topk == 2048
            ):
                return self._forward_npu_lsa_shortlist(
                    q.view(-1, self.n_heads, self.head_dim), past_key_states, weights,
                    actual_seq_lengths_q, actual_seq_lengths_kv, block_table, layer_id, pool,
                )
            return self._forward_npu_lsa_indexer(
                q.view(-1, self.n_heads, self.head_dim),
                past_key_states,
                weights,
                actual_seq_lengths_q,
                actual_seq_lengths_kv,
                block_table[: actual_seq_lengths_q.numel()]
                if is_prefill
                else block_table,
            )
        if (
            is_prefill
            and self.dsa_enable_prefill_cp
            and forward_batch.attn_cp_metadata is not None
        ):
            topk_indices = self.do_npu_cp_balance_indexer(
                q.view(-1, self.n_heads, self.head_dim),
                past_key_states,
                weights,
                actual_seq_lengths_q,
                actual_seq_lengths_kv,
                block_table,
            )
            return topk_indices
        else:
            block_table = (
                block_table[: actual_seq_lengths_q.size()[0]]
                if is_prefill
                else block_table
            )
            query = q.view(-1, self.n_heads, self.head_dim)
            # The full width for the gather, NOT query.shape[0] (already cut).
            num_query_tokens = bs
            if shard is not None:
                if not q_sliced_early:
                    query = shard.take(query)
                # A late take: under _use_ag_after_qlora weights is gathered
                # to full width above, so an earlier slice would cut twice.
                weights = shard.take(weights)
                actual_seq_lengths_q = shard.actual_seq_lengths_q
                actual_seq_lengths_kv = shard.actual_seq_lengths_kv

            if use_quant_indexer:
                query, query_scale = _quantize_npu_indexer_activation(
                    query,
                    pool.indexer_hadamard_128,
                    pool.dtype,
                )
                topk_indices = torch_npu.npu_quant_lightning_indexer(
                    query=query,
                    key=past_key_states,
                    weights=weights,
                    query_dequant_scale=query_scale,
                    key_dequant_scale=pool.get_index_k_scale_buffer(layer_id),
                    actual_seq_lengths_query=actual_seq_lengths_q.to(torch.int32),
                    actual_seq_lengths_key=actual_seq_lengths_kv.to(
                        device=k.device, dtype=torch.int32
                    ),
                    block_table=block_table,
                    layout_query="TND",
                    layout_key="PA_BSND",
                    sparse_count=self.index_topk,
                    sparse_mode=3,
                    query_quant_mode=0,
                    key_quant_mode=0,
                ).squeeze(1)
            else:
                topk_indices = torch_npu.npu_lightning_indexer(
                    query=query,
                    key=past_key_states,
                    weights=weights,
                    actual_seq_lengths_query=actual_seq_lengths_q.to(torch.int32),
                    actual_seq_lengths_key=actual_seq_lengths_kv.to(k.device).to(
                        torch.int32
                    ),
                    block_table=block_table,
                    layout_query="TND",
                    layout_key="PA_BSND",
                    sparse_count=self.index_topk,
                    sparse_mode=3,
                )[0].squeeze(1)
            if shard is not None:
                topk_indices = shard.gather(topk_indices, num_query_tokens)
            # Keep DSA top-k as [T, K]; NPU attention expands it when needed.
            return topk_indices

    def do_npu_cp_balance_indexer(
        self,
        q,
        past_key_states,
        indexer_weights,
        actual_seq_lengths_q,
        actual_seq_lengths_kv,
        block_table,
    ):
        # V2: Q is local (sharded); single indexer call against full KV.
        if indexer_weights is not None:
            indexer_weights = indexer_weights.contiguous().view(
                -1, indexer_weights.shape[-1]
            )
        topk_indices = torch_npu.npu_lightning_indexer(
            query=q,
            key=past_key_states,
            weights=indexer_weights,
            actual_seq_lengths_query=actual_seq_lengths_q.to(
                device=q.device, dtype=torch.int32
            ),
            actual_seq_lengths_key=actual_seq_lengths_kv.to(
                device=q.device, dtype=torch.int32
            ),
            block_table=block_table,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=self.index_topk,
            sparse_mode=3,
        )
        return topk_indices[0].squeeze(1)


def scattered_to_tp_attn_full(
    hidden_states: torch.Tensor,
    forward_batch,
) -> torch.Tensor:
    hidden_states, local_hidden_states = (
        torch.empty(
            (forward_batch.input_ids.shape[0], hidden_states.shape[1]),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        ),
        hidden_states,
    )
    attn_tp_all_gather_into_tensor(hidden_states, local_hidden_states.contiguous())
    return hidden_states
