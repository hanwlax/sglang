#!/usr/bin/env python3
"""Single-card Ascend 950DT precision verification for LongCat-2.0 operators.

Covers the highest-risk operator paths on Ascend 950DT:
  1. indexer : torch.ops.npu.mlp_lightning_indexer (long KV, B=1/2/4, q_len=1/4,
               init=16/local=1024, shrink->grow workspace reuse, async burst)
  2. oe      : torch.ops.npu.compute_n_gram_ids & update_oe_token_table
               (in-place buffer reuse race stress + max_context_len=262144)
  3. sfa     : torch_npu.npu_sparse_flash_attention (PA_BSND, page_size=128,
               -1 padded short KV + long KV up to 131072, q_len=1/4/16)
  4. fp8     : native G-B block-FP8 linear & grouped matmul (LongCat-2.0 shapes,
               empty/unbalanced experts, repeatability)
  5. extra   : zero_experts_compute_identity_triton (K=12, D=8192, mask=-1),
               fused_split_qk_norm (1536/512/64), npu_transpose_batchmatmul,
               and DeepseekScalingRotaryEmbedding (deepseek_yarn up to 262k)

Use --cpu-selftest on a CPU host to verify all reference calculations.
"""

from __future__ import annotations

import argparse
import math
import sys
import traceback
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

# LongCat-2.0 exact hyperparameters (verified from config.json).
LONGCAT_INDEX_HEADS = 32
LONGCAT_INDEX_HEAD_DIM = 128
LONGCAT_INDEX_TOPK = 2048
LONGCAT_INDEX_INIT = 16
LONGCAT_INDEX_LOCAL = 1024
LONGCAT_PAGE_SIZE = 128

LONGCAT_VOCAB_SIZE = 163840
LONGCAT_OE_N = 5
LONGCAT_OE_K = 4
LONGCAT_OE_M = int(100.567 * LONGCAT_VOCAB_SIZE)
LONGCAT_EOS_ID = 2
LONGCAT_MAX_CONTEXT_LEN = 262144

LONGCAT_SFA_LOCAL_HEADS = 4  # 64 heads / attn_tp_size=16 (TP32, DP2)
LONGCAT_Q_LORA_RANK = 1536
LONGCAT_KV_LORA_RANK = 512
LONGCAT_QK_NOPE_DIM = 128
LONGCAT_QK_ROPE_DIM = 64
LONGCAT_V_HEAD_DIM = 128
LONGCAT_SFA_SCALE = (128 + 64) ** -0.5

LONGCAT_HIDDEN_SIZE = 8192
LONGCAT_NUM_ROUTED_EXPERTS = 768
LONGCAT_ZERO_EXPERT_NUM = 128
LONGCAT_MOE_TOPK = 12
LONGCAT_ROUTED_SCALING_FACTOR = 9.0
LONGCAT_RMS_NORM_EPS = 1e-5
LONGCAT_ROPE_THETA = 1000000.0
LONGCAT_ROPE_SCALING = {
    "rope_type": "deepseek_yarn",
    "factor": 120,
    "original_max_position_embeddings": 8192,
    "beta_fast": 32,
    "beta_slow": 1,
    "mscale": 1,
    "mscale_all_dim": 1,
}


# ---------------------------------------------------------------------------
# Reference implementations (CPU)
# ---------------------------------------------------------------------------


def ref_mlp_lightning_indexer_scores(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    q_lens: Sequence[int],
    kv_lens: Sequence[int],
    block_table: torch.Tensor,
    init_num: int,
    local_num: int,
) -> List[Tuple[int, int, torch.Tensor]]:
    """Return list of (visible_len, kv_len, fp32_scores[kv_len]) per query row."""
    page_size = key.shape[1]
    head_dim = key.shape[-1]
    window_score = torch.finfo(torch.float32).max / 2
    results = []
    q_off = 0
    for b, (ql, kvl) in enumerate(zip(q_lens, kv_lens)):
        num_pages = (kvl + page_size - 1) // page_size
        pages = block_table[b, :num_pages].long()
        k_flat = key[pages].reshape(-1, head_dim)[:kvl].float()  # [kvl, D]
        q_b = query[q_off : q_off + ql].float()  # [ql, H, D]
        w_b = weights[q_off : q_off + ql].float()  # [ql, H]
        # [ql, H, kvl] -> relu -> weighted sum over H -> [ql, kvl]
        scores = (torch.einsum("qhd,kd->qhk", q_b, k_flat).relu() * w_b.unsqueeze(-1)).sum(dim=1)
        scores = scores.clamp_max(window_score / 2)
        pos = torch.arange(kvl, dtype=torch.int64)
        for qi in range(ql):
            visible = kvl - ql + qi + 1
            row_scores = scores[qi].clone()
            preferred = torch.zeros(kvl, dtype=torch.bool)
            if init_num > 0:
                preferred |= pos < init_num
            if local_num > 0:
                preferred |= pos >= (visible - local_num)
            row_scores.masked_fill_(preferred, window_score)
            row_scores.masked_fill_(pos >= visible, float("-inf"))
            results.append((visible, kvl, row_scores))
        q_off += ql
    return results


def verify_indexer_output(
    indices: torch.Tensor,
    ref_rows: List[Tuple[int, int, torch.Tensor]],
    topk: int,
    init_num: int,
    local_num: int,
) -> Optional[str]:
    """Return None on exact pass, or a diagnostic string on the first mismatch."""
    expected_shape = (len(ref_rows), 1, topk)
    if tuple(indices.shape) != expected_shape or indices.dtype != torch.int32:
        return f"bad shape/dtype: got {tuple(indices.shape)}/{indices.dtype}, expected {expected_shape}/int32"

    for row_idx, (visible, kvl, scores) in enumerate(ref_rows):
        raw = indices[row_idx, 0]
        bad_range = (raw < -1) | (raw >= kvl)
        if bad_range.any():
            slot = int(bad_range.nonzero()[0, 0])
            return f"row={row_idx} slot={slot} index={int(raw[slot])} out_of_range [0,{kvl})"

        valid_mask = raw >= 0
        valid_count = int(valid_mask.sum())
        expected_valid = min(topk, visible)
        if valid_count != expected_valid:
            return f"row={row_idx} valid_count={valid_count} expected={expected_valid} (visible={visible})"

        chosen = raw[valid_mask].long()
        if chosen.numel() > 1:
            ordered = chosen.sort().values
            dup = ordered[1:] == ordered[:-1]
            if dup.any():
                val = int(ordered[int(dup.nonzero()[0, 0])])
                return f"row={row_idx} duplicate index={val}"

        if (chosen >= visible).any():
            bad_pos = int(chosen[(chosen >= visible).nonzero()[0, 0]])
            return f"row={row_idx} causal violation: index={bad_pos} >= visible={visible}"

        # Explicit init & local window coverage check (diagnoses ProcessLD early stop / tail drop).
        chosen_set_mask = torch.zeros(visible, dtype=torch.bool)
        chosen_set_mask[chosen] = True

        if init_num > 0:
            init_end = min(init_num, visible)
            missing_init = (~chosen_set_mask[:init_end]).nonzero(as_tuple=False).flatten()
            if missing_init.numel() > 0:
                return (
                    f"row={row_idx} MISSING init tokens: {missing_init.numel()}/{init_end} "
                    f"(first={int(missing_init[0])}, last={int(missing_init[-1])})"
                )
        if local_num > 0:
            local_start = max(0, visible - local_num)
            missing_local = (~chosen_set_mask[local_start:visible]).nonzero(as_tuple=False).flatten()
            if missing_local.numel() > 0:
                abs_missing = missing_local + local_start
                return (
                    f"row={row_idx} MISSING local window tokens (ProcessLD tail drop suspect!): "
                    f"{missing_local.numel()}/{visible - local_start} missing in [{local_start},{visible}) "
                    f"(first={int(abs_missing[0])}, last={int(abs_missing[-1])})"
                )

        # Exact score multiset comparison (ties allowed to pick different indices).
        expected_vals = scores.topk(expected_valid, dim=-1).values
        actual_vals = scores[chosen].sort(descending=True).values
        mismatch = actual_vals != expected_vals
        if mismatch.any():
            rank = int(mismatch.nonzero()[0, 0])
            return (
                f"row={row_idx} score multiset mismatch at rank={rank}: "
                f"actual={float(actual_vals[rank]):.9g} expected={float(expected_vals[rank]):.9g} "
                f"(visible={visible}, kvl={kvl})"
            )
    return None


def make_oe_tables() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_grams = (LONGCAT_OE_N - 1) * LONGCAT_OE_K
    exclusive_sums = torch.zeros(n_grams + 1, dtype=torch.int32)
    for i in range(n_grams):
        exclusive_sums[i + 1] = exclusive_sums[i] + int(LONGCAT_OE_M + i * 2 + 1)

    oe_mods = torch.zeros((LONGCAT_OE_N - 1, LONGCAT_OE_K), dtype=torch.int32)
    oe_weights = torch.zeros((LONGCAT_OE_N - 1, LONGCAT_OE_K, LONGCAT_OE_N), dtype=torch.int32)
    for n in range(2, LONGCAT_OE_N + 1):
        for k in range(LONGCAT_OE_K):
            mod = LONGCAT_OE_M + 2 * ((n - 2) * LONGCAT_OE_K + k) + 1
            oe_mods[n - 2, k] = mod
            for delta in range(LONGCAT_OE_N):
                oe_weights[n - 2, k, delta] = pow(LONGCAT_VOCAB_SIZE, delta, mod)
    return oe_weights, oe_mods, exclusive_sums


def ref_compute_n_gram_ids(
    oe_weights: torch.Tensor,
    oe_mods: torch.Tensor,
    exclusive_sums: torch.Tensor,
    context: torch.Tensor,
) -> torch.Tensor:
    """Exact reference matching NgramEmbedding._compute_n_gram_ids_npu."""
    size, ctx_len = context.shape
    assert ctx_len == LONGCAT_OE_N
    n_grams = (LONGCAT_OE_N - 1) * LONGCAT_OE_K
    out = torch.empty((size, n_grams), dtype=torch.int32)
    ctx_list = context.tolist()
    mods_list = oe_mods.tolist()
    weights_list = oe_weights.tolist()
    sums_list = exclusive_sums.tolist()

    for i in range(size):
        row = ctx_list[i]
        for n in range(LONGCAT_OE_N - 1):
            for k in range(LONGCAT_OE_K):
                mod = mods_list[n][k]
                acc = 0
                for j in range(n + 2):
                    pos = ctx_len - 1 - j
                    if pos < 0:
                        break
                    tok = row[pos]
                    if tok < 0:
                        break
                    acc += (tok * weights_list[n][k][j]) % mod
                acc %= mod
                idx = n * LONGCAT_OE_K + k
                out[i, idx] = acc + sums_list[idx]
    return out


def ref_sparse_flash_attention(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope_cache: torch.Tensor,
    k_pe_cache: torch.Tensor,
    sparse_indices: torch.Tensor,
    block_table: torch.Tensor,
    q_lens: Sequence[int],
    kv_lens: Sequence[int],
    scale: float,
) -> torch.Tensor:
    """CPU FP32 reference for TND query + PA_BSND paged KV sparse attention."""
    page_size = k_nope_cache.shape[1]
    out = torch.empty_like(q_nope, dtype=torch.float32)
    q_off = 0
    for b, (ql, kvl) in enumerate(zip(q_lens, kv_lens)):
        num_pages = (kvl + page_size - 1) // page_size
        pages = block_table[b, :num_pages].long()
        kn = k_nope_cache[pages].reshape(-1, k_nope_cache.shape[-1])[:kvl].float()
        kp = k_pe_cache[pages].reshape(-1, k_pe_cache.shape[-1])[:kvl].float()
        for qi in range(ql):
            row = q_off + qi
            visible = kvl - ql + qi + 1
            idx = sparse_indices[row, 0].long()
            valid = (idx >= 0) & (idx < visible)
            sel = idx[valid]
            if sel.numel() == 0:
                out[row].zero_()
                continue
            qn = q_nope[row].float()  # [H, 512]
            qp = q_pe[row].float()  # [H, 64]
            logits = (qn @ kn[sel].T + qp @ kp[sel].T) * scale  # [H, S]
            probs = torch.softmax(logits, dim=-1)
            out[row] = probs @ kn[sel]
        q_off += ql
    return out


def ref_zero_experts_identity(
    expert_indices: torch.Tensor,
    expert_scales: torch.Tensor,
    hidden_states: torch.Tensor,
    num_experts: int,
    identity_mask_value: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CPU reference matching zero_experts_compute_identity_triton."""
    idx = expert_indices.clone()
    scales = expert_scales.clone()
    mask = idx >= num_experts
    zero_scales_sum = torch.where(mask, scales, torch.zeros_like(scales)).sum(dim=-1, keepdim=True)
    zero_result = (hidden_states.float() * zero_scales_sum.float()).to(hidden_states.dtype)

    out_scales = torch.where(mask, torch.zeros_like(scales), scales)
    identity_fill = torch.full_like(idx, identity_mask_value)
    all_zero = (~mask).sum(dim=-1) == 0
    if all_zero.any():
        identity_fill[all_zero, 0] = 0
    out_idx = torch.where(mask, identity_fill, idx)
    return zero_result, out_idx, out_scales


def ref_split_qk_norm(
    fused_qkv: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    q_lora_rank: int,
    kv_lora_rank: int,
    qk_rope_dim: int,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CPU FP32 reference for split + RMSNorm on Q/K latents."""
    q_raw, k_raw, k_pe_raw = fused_qkv.split([q_lora_rank, kv_lora_rank, qk_rope_dim], dim=-1)
    q_f = q_raw.float()
    q_norm = q_f * torch.rsqrt(q_f.pow(2).mean(dim=-1, keepdim=True) + eps) * q_weight.float()
    k_f = k_raw.float()
    k_norm = k_f * torch.rsqrt(k_f.pow(2).mean(dim=-1, keepdim=True) + eps) * kv_weight.float()
    return q_norm, k_norm.unsqueeze(1), k_pe_raw.unsqueeze(1).float()


def compare_tensors(actual: torch.Tensor, expected: torch.Tensor) -> Dict[str, float]:
    a = actual.detach().cpu().float()
    e = expected.detach().cpu().float()
    nan_a = int(torch.isnan(a).sum())
    inf_a = int(torch.isinf(a).sum())
    diff = a - e
    max_abs = float(diff.abs().max()) if diff.numel() else 0.0
    e_norm = float(e.norm())
    rel_l2 = float(diff.norm() / e_norm) if e_norm > 0 else float(diff.norm())
    cos = float(F.cosine_similarity(a.flatten(), e.flatten(), dim=0)) if a.numel() else 1.0
    return {
        "nan": nan_a,
        "inf": inf_a,
        "max_abs": max_abs,
        "rel_l2": rel_l2,
        "cos": cos,
    }


# ---------------------------------------------------------------------------
# Suite 1: mlp_lightning_indexer (NPU)
# ---------------------------------------------------------------------------


def run_indexer_suite(device: torch.device, repeats: int) -> bool:
    print("\n" + "=" * 72)
    print("[SUITE 1] mlp_lightning_indexer (long KV, ProcessLD workspace reuse, init+local)")
    print("=" * 72)
    ok = True
    gen = torch.Generator(device="cpu").manual_seed(20261130)

    max_kv = 65537
    max_pages = math.ceil(max_kv / LONGCAT_PAGE_SIZE) + 16
    # Binary fractions => exact FP32 dot products with zero BF16->FP32 ambiguity.
    key_cpu = (
        torch.randint(-4, 5, (max_pages, LONGCAT_PAGE_SIZE, 1, LONGCAT_INDEX_HEAD_DIM), generator=gen)
        .to(torch.bfloat16)
        / 4
    )
    key_npu = key_cpu.to(device)

    # Sequence of shapes explicitly alternating large -> small -> large to stress
    # workspace reuse and Scalar D-Cache staleness in ProcessLD.
    cases = [
        ("decode_b1_2049", [1], [2049]),
        ("verify_b1_4098_boundary", [4], [4098]),
        ("verify_b1_3073_shrink", [4], [3073]),
        ("verify_b1_8195_grow", [4], [8195]),
        ("verify_b2_hetero_4098_16387", [4, 4], [4098, 16387]),
        ("verify_b2_shrink_2561_4096", [4, 4], [2561, 4096]),
        ("verify_b4_mixed_2k_to_16k", [4, 4, 4, 4], [2049, 4098, 8195, 16387]),
        ("decode_b2_32771_6145", [1, 1], [32771, 6145]),
        ("verify_b1_32771_long", [4], [32771]),
        ("decode_b1_65537_vlong", [1], [65537]),
        ("verify_b1_65537_vlong", [4], [65537]),
        ("verify_b1_4097_after_65k", [4], [4097]),
    ]

    for name, q_lens, kv_lens in cases:
        total_q = sum(q_lens)
        q_cpu = (
            torch.randint(-4, 5, (total_q, LONGCAT_INDEX_HEADS, LONGCAT_INDEX_HEAD_DIM), generator=gen)
            .to(torch.bfloat16)
            / 4
        )
        w_cpu = torch.randint(-4, 5, (total_q, LONGCAT_INDEX_HEADS), generator=gen).float() / 8
        req_pages = [math.ceil(k / LONGCAT_PAGE_SIZE) for k in kv_lens]
        max_req_pages = max(req_pages)
        bt_cpu = torch.full((len(kv_lens), max_req_pages), 0, dtype=torch.int32)
        for b, npg in enumerate(req_pages):
            bt_cpu[b, :npg] = torch.randperm(max_pages, generator=gen, dtype=torch.int32)[:npg]

        cu_q = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0).tolist()), dtype=torch.int64)
        cu_k = torch.tensor([0] + list(torch.tensor(kv_lens).cumsum(0).tolist()), dtype=torch.int64)

        ref_rows = ref_mlp_lightning_indexer_scores(
            q_cpu, key_cpu, w_cpu, q_lens, kv_lens, bt_cpu, LONGCAT_INDEX_INIT, LONGCAT_INDEX_LOCAL
        )

        indices_npu, _ = torch.ops.npu.mlp_lightning_indexer(
            q_cpu.to(device),
            key_npu,
            w_cpu.to(device),
            cur_seq_lengths_query=cu_q.to(device),
            cur_seq_lengths_key=cu_k.to(device),
            block_table=bt_cpu.to(device),
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=LONGCAT_INDEX_TOPK,
            kv_block_len=1,
            q_block_len=1,
            init_num=LONGCAT_INDEX_INIT,
            local_num=LONGCAT_INDEX_LOCAL,
            sparse_mode=3,
            return_value=False,
        )
        torch.npu.synchronize()
        err = verify_indexer_output(
            indices_npu.cpu(), ref_rows, LONGCAT_INDEX_TOPK, LONGCAT_INDEX_INIT, LONGCAT_INDEX_LOCAL
        )
        if err is None:
            print(f"  [PASS] {name}: q_lens={q_lens} kv_lens={kv_lens}")
        else:
            print(f"  [FAIL] {name}: q_lens={q_lens} kv_lens={kv_lens} -> {err}")
            ok = False

    # Async back-to-back burst alternating small/large kv_len on the same stream.
    burst_configs = [([4, 4], [3073, 4098]), ([4, 4], [16387, 8195])]
    prepared = []
    for q_lens, kv_lens in burst_configs:
        total_q = sum(q_lens)
        q_cpu = (
            torch.randint(-4, 5, (total_q, LONGCAT_INDEX_HEADS, LONGCAT_INDEX_HEAD_DIM), generator=gen)
            .to(torch.bfloat16)
            / 4
        )
        w_cpu = torch.randint(-4, 5, (total_q, LONGCAT_INDEX_HEADS), generator=gen).float() / 8
        max_req_pages = math.ceil(max(kv_lens) / LONGCAT_PAGE_SIZE)
        bt_cpu = torch.zeros((len(kv_lens), max_req_pages), dtype=torch.int32)
        for b, k in enumerate(kv_lens):
            npg = math.ceil(k / LONGCAT_PAGE_SIZE)
            bt_cpu[b, :npg] = torch.randperm(max_pages, generator=gen, dtype=torch.int32)[:npg]
        cu_q = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0).tolist()), dtype=torch.int64)
        cu_k = torch.tensor([0] + list(torch.tensor(kv_lens).cumsum(0).tolist()), dtype=torch.int64)
        ref_rows = ref_mlp_lightning_indexer_scores(
            q_cpu, key_cpu, w_cpu, q_lens, kv_lens, bt_cpu, LONGCAT_INDEX_INIT, LONGCAT_INDEX_LOCAL
        )
        prepared.append((q_cpu.to(device), w_cpu.to(device), cu_q.to(device), cu_k.to(device), bt_cpu.to(device), ref_rows))

    outs = []
    for step in range(repeats):
        q_d, w_d, cu_q_d, cu_k_d, bt_d, _ = prepared[step % len(prepared)]
        idx_d, _ = torch.ops.npu.mlp_lightning_indexer(
            q_d,
            key_npu,
            w_d,
            cur_seq_lengths_query=cu_q_d,
            cur_seq_lengths_key=cu_k_d,
            block_table=bt_d,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=LONGCAT_INDEX_TOPK,
            kv_block_len=1,
            q_block_len=1,
            init_num=LONGCAT_INDEX_INIT,
            local_num=LONGCAT_INDEX_LOCAL,
            sparse_mode=3,
            return_value=False,
        )
        outs.append((step, idx_d))
    torch.npu.synchronize()

    burst_fails = 0
    first_burst_err = None
    for step, idx_d in outs:
        ref_rows = prepared[step % len(prepared)][-1]
        err = verify_indexer_output(
            idx_d.cpu(), ref_rows, LONGCAT_INDEX_TOPK, LONGCAT_INDEX_INIT, LONGCAT_INDEX_LOCAL
        )
        if err is not None:
            burst_fails += 1
            if first_burst_err is None:
                first_burst_err = f"step={step}: {err}"
    if burst_fails == 0:
        print(f"  [PASS] async_burst_alternating_kv ({repeats}/{repeats} exact)")
    else:
        print(f"  [FAIL] async_burst_alternating_kv ({burst_fails}/{repeats} failed) -> {first_burst_err}")
        ok = False

    return ok


# ---------------------------------------------------------------------------
# Suite 2: OE (compute_n_gram_ids & update_oe_token_table)
# ---------------------------------------------------------------------------


def run_oe_suite(device: torch.device, repeats: int) -> bool:
    print("\n" + "=" * 72)
    print("[SUITE 2] Over-Embedding (compute_n_gram_ids race/reuse + update_oe_token_table 262k)")
    print("=" * 72)
    ok = True
    gen = torch.Generator(device="cpu").manual_seed(20261131)

    oe_weights, oe_mods, exclusive_sums = make_oe_tables()
    oe_weights_d = oe_weights.to(device)
    oe_mods_d = oe_mods.to(device)
    exclusive_sums_d = exclusive_sums.to(device)

    for size in (1, 2, 4, 8, 64, 512, 1024):
        # Pre-allocate fixed device buffers and overwrite context in-place to
        # simulate PyTorch caching allocator reuse across decode steps.
        ctx_d = torch.empty((size, LONGCAT_OE_N), dtype=torch.int32, device=device)
        tok_d = torch.empty((size,), dtype=torch.int32, device=device)
        req_sums_d = torch.arange(1, size + 1, dtype=torch.int32, device=device)
        row_idx_d = torch.arange(size, dtype=torch.int64, device=device)
        col_starts_d = torch.full((size,), LONGCAT_OE_N - 1, dtype=torch.int32, device=device)

        mismatches = 0
        first_err = None
        for r in range(repeats):
            ctx_cpu = torch.randint(0, LONGCAT_VOCAB_SIZE, (size, LONGCAT_OE_N), generator=gen, dtype=torch.int32)
            # Inject edge cases: negative history masks, repeated tokens, EOS.
            if size >= 1:
                ctx_cpu[0, :2] = -1
            if size >= 2:
                ctx_cpu[1, :] = 12345  # repeated token
            if size >= 4:
                ctx_cpu[2, 2] = -1
                ctx_cpu[3, -1] = LONGCAT_EOS_ID

            expected = ref_compute_n_gram_ids(oe_weights, oe_mods, exclusive_sums, ctx_cpu)
            ctx_d.copy_(ctx_cpu)
            tok_d.copy_(ctx_cpu[:, -1])
            out_d = torch.ops.npu.compute_n_gram_ids(
                oe_weights_d,
                oe_mods_d,
                exclusive_sums_d,
                tok_d,
                req_sums_d,
                ctx_d,
                row_idx_d,
                col_starts_d,
                batch_size=size,
                oe_n=LONGCAT_OE_N,
                oe_k=LONGCAT_OE_K,
                max_context_len=LONGCAT_OE_N,
            )
            out_cpu = out_d.cpu()
            diff_mask = out_cpu != expected
            if diff_mask.any():
                mismatches += 1
                if first_err is None:
                    pos = diff_mask.nonzero()[0].tolist()
                    first_err = (
                        f"rep={r} pos={pos} actual={int(out_cpu[pos[0], pos[1]])} "
                        f"expected={int(expected[pos[0], pos[1]])} ctx={ctx_cpu[pos[0]].tolist()}"
                    )
        if mismatches == 0:
            print(f"  [PASS] compute_n_gram_ids size={size} ({repeats}/{repeats} exact)")
        else:
            print(f"  [FAIL] compute_n_gram_ids size={size} ({mismatches}/{repeats} failed) -> {first_err}")
            ok = False

    # Async back-to-back burst (no host sync between launches) reusing fixed ctx_d via D2D copy.
    burst_size = 64
    ctx_pool = [
        torch.randint(0, LONGCAT_VOCAB_SIZE, (burst_size, LONGCAT_OE_N), generator=gen, dtype=torch.int32)
        for _ in range(repeats)
    ]
    expected_pool = [ref_compute_n_gram_ids(oe_weights, oe_mods, exclusive_sums, c) for c in ctx_pool]
    ctx_pool_d = [c.to(device) for c in ctx_pool]
    ctx_reuse_d = torch.empty((burst_size, LONGCAT_OE_N), dtype=torch.int32, device=device)
    tok_reuse_d = torch.empty((burst_size,), dtype=torch.int32, device=device)
    req_sums_d = torch.arange(1, burst_size + 1, dtype=torch.int32, device=device)
    row_idx_d = torch.arange(burst_size, dtype=torch.int64, device=device)
    col_starts_d = torch.full((burst_size,), LONGCAT_OE_N - 1, dtype=torch.int32, device=device)
    burst_outs = []
    for c_d in ctx_pool_d:
        ctx_reuse_d.copy_(c_d)
        tok_reuse_d.copy_(c_d[:, -1])
        burst_outs.append(
            torch.ops.npu.compute_n_gram_ids(
                oe_weights_d,
                oe_mods_d,
                exclusive_sums_d,
                tok_reuse_d,
                req_sums_d,
                ctx_reuse_d,
                row_idx_d,
                col_starts_d,
                batch_size=burst_size,
                oe_n=LONGCAT_OE_N,
                oe_k=LONGCAT_OE_K,
                max_context_len=LONGCAT_OE_N,
            )
        )
    torch.npu.synchronize()
    async_mismatches = 0
    first_async_err = None
    for r, (out_d, exp) in enumerate(zip(burst_outs, expected_pool)):
        out_cpu = out_d.cpu()
        diff_mask = out_cpu != exp
        if diff_mask.any():
            async_mismatches += 1
            if first_async_err is None:
                pos = diff_mask.nonzero()[0].tolist()
                first_async_err = (
                    f"step={r} pos={pos} actual={int(out_cpu[pos[0], pos[1]])} "
                    f"expected={int(exp[pos[0], pos[1]])}"
                )
    if async_mismatches == 0:
        print(f"  [PASS] compute_n_gram_ids async_burst size={burst_size} ({repeats}/{repeats} exact)")
    else:
        print(f"  [FAIL] compute_n_gram_ids async_burst ({async_mismatches}/{repeats} failed) -> {first_async_err}")
        ok = False

    # Test update_oe_token_table at exact max_context_len=262144.
    num_rows = 8
    table_cpu = torch.full((num_rows, LONGCAT_MAX_CONTEXT_LEN), -7, dtype=torch.int32)
    table_d = table_cpu.to(device)
    empty_ignore = torch.empty((0,), dtype=torch.int32, device=device)

    update_steps = [
        ("prefill_chunk", [0, 3], [0, 512], [512, 512]),
        ("decode_mid", [0, 3], [4096, 32768], [1, 1]),
        ("verify_4tok_long", [0, 3], [131071, 200000], [4, 4]),
        ("tail_boundary", [7], [262140], [4]),
    ]
    for name, rows, starts, lens in update_steps:
        toks = torch.randint(10, LONGCAT_VOCAB_SIZE, (sum(lens),), generator=gen, dtype=torch.int32)
        off = 0
        for r, s, l in zip(rows, starts, lens):
            table_cpu[r, s : s + l] = toks[off : off + l]
            off += l
        torch.ops.npu.update_oe_token_table(
            toks.to(device),
            torch.tensor(lens, dtype=torch.int32, device=device),
            torch.tensor(rows, dtype=torch.int64, device=device),
            torch.tensor(starts, dtype=torch.int32, device=device),
            empty_ignore,
            batch_size=len(rows),
            max_context_len=LONGCAT_MAX_CONTEXT_LEN,
            oe_token_table=table_d,
        )
        torch.npu.synchronize()
        got = table_d.cpu()
        if torch.equal(got, table_cpu):
            print(f"  [PASS] update_oe_token_table {name} (max_context_len={LONGCAT_MAX_CONTEXT_LEN})")
        else:
            bad = (got != table_cpu).nonzero()[0].tolist()
            print(
                f"  [FAIL] update_oe_token_table {name}: first mismatch at {bad} "
                f"got={int(got[bad[0], bad[1]])} expected={int(table_cpu[bad[0], bad[1]])}"
            )
            ok = False

    return ok


# ---------------------------------------------------------------------------
# Suite 3: npu_sparse_flash_attention (arch35 SFA)
# ---------------------------------------------------------------------------


def run_sfa_suite(device: torch.device) -> bool:
    import torch_npu

    print("\n" + "=" * 72)
    print("[SUITE 3] torch_npu.npu_sparse_flash_attention (PA_BSND, page_size=128, long KV)")
    print("=" * 72)
    ok = True
    gen = torch.Generator(device="cpu").manual_seed(20261132)

    max_kv = 131072
    max_pages = math.ceil(max_kv / LONGCAT_PAGE_SIZE) + 8
    k_nope_cpu = (torch.randn((max_pages, LONGCAT_PAGE_SIZE, 1, LONGCAT_KV_LORA_RANK), generator=gen) * 0.25).to(
        torch.bfloat16
    )
    k_pe_cpu = (torch.randn((max_pages, LONGCAT_PAGE_SIZE, 1, LONGCAT_QK_ROPE_DIM), generator=gen) * 0.25).to(
        torch.bfloat16
    )
    k_nope_d = k_nope_cpu.to(device)
    k_pe_d = k_pe_cpu.to(device)

    cases = [
        ("sfa_prefill_b1_512_pad", [16], [512]),
        ("sfa_decode_b1_4097", [1], [4097]),
        ("sfa_verify_b2_4098_16385", [4, 4], [4098, 16385]),
        ("sfa_verify_b1_65537", [4], [65537]),
        ("sfa_decode_b1_131072", [1], [131072]),
    ]

    for name, q_lens, kv_lens in cases:
        total_q = sum(q_lens)
        q_nope_cpu = (torch.randn((total_q, LONGCAT_SFA_LOCAL_HEADS, LONGCAT_KV_LORA_RANK), generator=gen) * 0.25).to(
            torch.bfloat16
        )
        q_pe_cpu = (torch.randn((total_q, LONGCAT_SFA_LOCAL_HEADS, LONGCAT_QK_ROPE_DIM), generator=gen) * 0.25).to(
            torch.bfloat16
        )
        max_req_pages = math.ceil(max(kv_lens) / LONGCAT_PAGE_SIZE)
        bt_cpu = torch.zeros((len(kv_lens), max_req_pages), dtype=torch.int32)
        for b, k in enumerate(kv_lens):
            npg = math.ceil(k / LONGCAT_PAGE_SIZE)
            bt_cpu[b, :npg] = torch.randperm(max_pages, generator=gen, dtype=torch.int32)[:npg]

        # Build realistic LongCat sparse indices:
        # - visible <= topk: all visible positions shuffled + -1 padding
        # - visible > topk : init 16 + local 1024 + 1008 random middle tokens, shuffled
        sparse_idx_cpu = torch.full((total_q, 1, LONGCAT_INDEX_TOPK), -1, dtype=torch.int32)
        row = 0
        for ql, kvl in zip(q_lens, kv_lens):
            for qi in range(ql):
                visible = kvl - ql + qi + 1
                if visible <= LONGCAT_INDEX_TOPK:
                    sel = torch.arange(0, visible, dtype=torch.int32)
                    sel = sel[torch.randperm(sel.numel(), generator=gen)]
                    sparse_idx_cpu[row, 0, :visible] = sel
                else:
                    init_part = torch.arange(0, LONGCAT_INDEX_INIT, dtype=torch.int32)
                    local_start = visible - LONGCAT_INDEX_LOCAL
                    local_part = torch.arange(local_start, visible, dtype=torch.int32)
                    mid_pool = torch.arange(LONGCAT_INDEX_INIT, local_start, dtype=torch.int32)
                    need_mid = LONGCAT_INDEX_TOPK - LONGCAT_INDEX_INIT - LONGCAT_INDEX_LOCAL
                    perm = torch.randperm(mid_pool.numel(), generator=gen)[:need_mid]
                    sel = torch.cat([init_part, mid_pool[perm], local_part])
                    # Shuffle order (LSA indexer returns score-sorted, not position-sorted).
                    sel = sel[torch.randperm(sel.numel(), generator=gen)]
                    sparse_idx_cpu[row, 0] = sel
                row += 1

        cu_q = torch.tensor(q_lens, dtype=torch.int32).cumsum(0, dtype=torch.int32)
        kv_t = torch.tensor(kv_lens, dtype=torch.int32)

        ref_out = ref_sparse_flash_attention(
            q_nope_cpu, q_pe_cpu, k_nope_cpu, k_pe_cpu, sparse_idx_cpu, bt_cpu, q_lens, kv_lens, LONGCAT_SFA_SCALE
        )
        attn_out, _, _ = torch_npu.npu_sparse_flash_attention(
            query=q_nope_cpu.to(device),
            key=k_nope_d,
            value=k_nope_d,
            query_rope=q_pe_cpu.to(device),
            key_rope=k_pe_d,
            sparse_indices=sparse_idx_cpu.to(device),
            scale_value=LONGCAT_SFA_SCALE,
            actual_seq_lengths_query=cu_q.to(device=device, dtype=torch.int32),
            actual_seq_lengths_kv=kv_t.to(device=device, dtype=torch.int32),
            block_table=bt_cpu.to(device),
            sparse_block_size=1,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=False,
        )
        torch.npu.synchronize()
        stats = compare_tensors(attn_out, ref_out)
        passed = stats["nan"] == 0 and stats["inf"] == 0 and stats["rel_l2"] < 0.02 and stats["cos"] > 0.999
        tag = "PASS" if passed else "FAIL"
        print(
            f"  [{tag}] {name}: nan={stats['nan']} inf={stats['inf']} "
            f"rel_l2={stats['rel_l2']:.6f} max_abs={stats['max_abs']:.6f} cos={stats['cos']:.6f}"
        )
        ok &= passed
    return ok


# ---------------------------------------------------------------------------
# Suite 4: Native G-B block-FP8 linear & grouped matmul (arch35)
# ---------------------------------------------------------------------------


def _dequant_block_fp8_weight_cpu(w_fp8: torch.Tensor, scale: torch.Tensor, block: int = 128) -> torch.Tensor:
    n, k = w_fp8.shape
    s = scale.float().repeat_interleave(block, dim=0)[:n].repeat_interleave(block, dim=1)[:, :k]
    return w_fp8.float() * s


def run_fp8_suite(device: torch.device) -> bool:
    print("\n" + "=" * 72)
    print("[SUITE 4] Native G-B block-FP8 (npu_w8a8_block_fp8_linear & grouped_matmul)")
    print("=" * 72)
    from sglang.kernels.ops.gemm.npu_block_fp8 import (
        npu_w8a8_block_fp8_grouped_matmul,
        npu_w8a8_block_fp8_linear,
    )

    ok = True
    gen = torch.Generator(device="cpu").manual_seed(20261133)

    # 4A. Linear (LongCat-2.0 real shapes)
    for m, n, k in [
        (1, 2112, 8192),  # fused_qkv_a_proj decode
        (4, 2112, 8192),  # fused_qkv_a_proj NEXTN verify
        (8, 1536, 8192),  # dense MLP shard
        (512, 1024, 1536),  # q_b_proj prefill
    ]:
        x_cpu = (torch.randn((m, k), generator=gen) * 0.5).to(torch.bfloat16)
        w_f32 = torch.randn((n, k), generator=gen) * 0.05
        # Quantize weight to 128x128 block FP8 E4M3.
        bn, bk = (n + 127) // 128, (k + 127) // 128
        w_pad = F.pad(w_f32, (0, bk * 128 - k, 0, bn * 128 - n))
        blocks = w_pad.view(bn, 128, bk, 128)
        amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-6)
        w_scale = (amax / 448.0).float()
        w_q = (blocks / w_scale[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_q = w_q.reshape(bn * 128, bk * 128)[:n, :k].contiguous()

        ref_w = _dequant_block_fp8_weight_cpu(w_q, w_scale)
        ref_y = x_cpu.float() @ ref_w.T

        x_d, w_d, s_d = x_cpu.to(device), w_q.to(device), w_scale.to(device)
        y1 = npu_w8a8_block_fp8_linear(x_d, w_d, s_d)
        y2 = npu_w8a8_block_fp8_linear(x_d, w_d, s_d)
        torch.npu.synchronize()
        stats = compare_tensors(y1, ref_y)
        deterministic = torch.equal(y1.cpu(), y2.cpu())
        passed = stats["nan"] == 0 and stats["inf"] == 0 and stats["rel_l2"] < 0.05 and deterministic
        tag = "PASS" if passed else "FAIL"
        print(
            f"  [{tag}] linear ({m}x{k}->{n}): nan={stats['nan']} inf={stats['inf']} "
            f"rel_l2={stats['rel_l2']:.6f} max_abs={stats['max_abs']:.6f} det={deterministic}"
        )
        ok &= passed

    # 4B. Grouped Matmul (24 local experts = 768 / EP32, including empty experts)
    num_experts = 24
    counts = [0, 3, 0, 1, 0, 0, 5, 0, 2, 0, 1, 0, 0, 4, 0, 0, 1, 0, 0, 2, 0, 1, 0, 0]
    total_m = sum(counts)
    for name, n, k in [("moe_w13", 4096, 8192), ("moe_w2", 8192, 2048)]:
        x_cpu = (torch.randn((total_m, k), generator=gen) * 0.5).to(torch.bfloat16)
        bn, bk = n // 128, k // 128
        w_q = torch.empty((num_experts, n, k), dtype=torch.float8_e4m3fn)
        w_s = torch.empty((num_experts, bn, bk), dtype=torch.float32)
        ref_y = torch.empty((total_m, n), dtype=torch.float32)
        off = 0
        for e, c in enumerate(counts):
            wf = torch.randn((n, k), generator=gen) * 0.05
            bl = wf.view(bn, 128, bk, 128)
            sc = (bl.abs().amax(dim=(1, 3)).clamp_min(1e-6) / 448.0).float()
            wq = (bl / sc[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(n, k)
            w_q[e] = wq
            w_s[e] = sc
            if c > 0:
                ref_y[off : off + c] = x_cpu[off : off + c].float() @ _dequant_block_fp8_weight_cpu(wq, sc).T
                off += c

        gl_counts = torch.tensor(counts, dtype=torch.int64, device=device)
        y1 = npu_w8a8_block_fp8_grouped_matmul(
            x_cpu.to(device), w_q.to(device), w_s.to(device), gl_counts, 1, torch.bfloat16
        )
        y2 = npu_w8a8_block_fp8_grouped_matmul(
            x_cpu.to(device), w_q.to(device), w_s.to(device), gl_counts, 1, torch.bfloat16
        )
        torch.npu.synchronize()
        stats = compare_tensors(y1, ref_y)
        deterministic = torch.equal(y1.cpu(), y2.cpu())
        passed = stats["nan"] == 0 and stats["inf"] == 0 and stats["rel_l2"] < 0.05 and deterministic
        tag = "PASS" if passed else "FAIL"
        print(
            f"  [{tag}] gmm {name} (E={num_experts}, M={total_m}, empty={counts.count(0)}): "
            f"nan={stats['nan']} inf={stats['inf']} rel_l2={stats['rel_l2']:.6f} "
            f"max_abs={stats['max_abs']:.6f} det={deterministic}"
        )
        ok &= passed

    return ok


# ---------------------------------------------------------------------------
# Suite 5: Remaining LongCat-2.0 single-card NPU ops
#   5A: zero_experts_compute_identity_triton (K=12, D=8192, mask=-1)
#   5B: fused_split_qk_norm (1536/512/64 vs CPU FP32 & unfused npu_rms_norm)
#   5C: torch_npu.npu_transpose_batchmatmul (q_nope@w_kc, attn_out@w_vc)
#   5D: DeepseekScalingRotaryEmbedding (deepseek_yarn, npu_interleave_rope)
# ---------------------------------------------------------------------------


class _SimpleRMSNormHolder:
    def __init__(self, weight: torch.Tensor, eps: float) -> None:
        self.weight = weight
        self.variance_epsilon = eps


def _interleaved_to_half(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([x[..., 0::2], x[..., 1::2]], dim=-1)


def _half_to_interleaved(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.stack([x[..., :half], x[..., half:]], dim=-1).reshape_as(x)


def run_extra_suite(device: torch.device, repeats: int) -> bool:
    import torch_npu
    from sgl_kernel_npu.moe.zero_experts_compute_identity import (
        zero_experts_compute_identity_triton,
    )
    from sgl_kernel_npu.norm.fused_split_qk_norm import fused_split_qk_norm
    from sglang.srt.layers.rotary_embedding.rope_variant import (
        DeepseekScalingRotaryEmbedding,
    )

    print("\n" + "=" * 72)
    print("[SUITE 5] Extra LongCat-2.0 ops (zero_experts, fused_split_qk_norm, bmm_T, YaRN RoPE)")
    print("=" * 72)
    ok = True
    gen = torch.Generator(device="cpu").manual_seed(20261134)

    # 5A. zero_experts_compute_identity_triton
    total_experts = LONGCAT_NUM_ROUTED_EXPERTS + LONGCAT_ZERO_EXPERT_NUM

    def _make_zero_expert_case(num_tokens: int, mode: str = "mixed") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = (torch.randn((num_tokens, LONGCAT_HIDDEN_SIZE), generator=gen) * 0.5).to(torch.bfloat16)
        logits = torch.randn((num_tokens, LONGCAT_MOE_TOPK), generator=gen)
        scales = (F.softmax(logits, dim=-1) * LONGCAT_ROUTED_SCALING_FACTOR).float()
        if mode == "all_routed":
            idx = torch.randint(0, LONGCAT_NUM_ROUTED_EXPERTS, (num_tokens, LONGCAT_MOE_TOPK), generator=gen, dtype=torch.int32)
        elif mode == "all_zero":
            idx = torch.randint(
                LONGCAT_NUM_ROUTED_EXPERTS, total_experts, (num_tokens, LONGCAT_MOE_TOPK), generator=gen, dtype=torch.int32
            )
        else:
            idx = torch.randint(0, total_experts, (num_tokens, LONGCAT_MOE_TOPK), generator=gen, dtype=torch.int32)
            # Bias ~35% slots to zero experts and guarantee corner rows when num_tokens >= 4.
            zero_pick = torch.rand((num_tokens, LONGCAT_MOE_TOPK), generator=gen) < 0.35
            z_ids = torch.randint(
                LONGCAT_NUM_ROUTED_EXPERTS, total_experts, (num_tokens, LONGCAT_MOE_TOPK), generator=gen, dtype=torch.int32
            )
            r_ids = torch.randint(
                0, LONGCAT_NUM_ROUTED_EXPERTS, (num_tokens, LONGCAT_MOE_TOPK), generator=gen, dtype=torch.int32
            )
            idx = torch.where(zero_pick, z_ids, r_ids)
            if num_tokens >= 4:
                idx[0] = r_ids[0]  # all routed
                idx[1] = z_ids[1]  # all 12 zero experts -> must set idx[1,0]=0, rest=-1
                idx[2] = r_ids[2]
                idx[2, -1] = z_ids[2, -1]  # single zero expert in last slot
        return h, idx, scales

    for tag_name, s_tok, mode in [
        ("zero_exp_s1_all_routed", 1, "all_routed"),
        ("zero_exp_s1_mixed", 1, "mixed"),
        ("zero_exp_s1_all_zero", 1, "all_zero"),
        ("zero_exp_s4_mixed", 4, "mixed"),
        ("zero_exp_s8_mixed", 8, "mixed"),
        ("zero_exp_s64_mixed", 64, "mixed"),
        ("zero_exp_s512_mixed", 512, "mixed"),
    ]:
        h_cpu, idx_cpu, sc_cpu = _make_zero_expert_case(s_tok, mode)
        ref_zero, ref_idx, ref_sc = ref_zero_experts_identity(
            idx_cpu, sc_cpu, h_cpu, LONGCAT_NUM_ROUTED_EXPERTS, identity_mask_value=-1
        )
        h_d = h_cpu.to(device)
        idx_d = idx_cpu.to(device)
        sc_d = sc_cpu.to(device)
        out_d = zero_experts_compute_identity_triton(
            expert_indices=idx_d,
            expert_scales=sc_d,
            num_experts=LONGCAT_NUM_ROUTED_EXPERTS,
            zero_expert_type="identity",
            hidden_states=h_d,
            identity_mask_value=-1,
        )
        torch.npu.synchronize()
        stats = compare_tensors(out_d, ref_zero)
        idx_exact = torch.equal(idx_d.cpu(), ref_idx)
        sc_max_err = float((sc_d.cpu() - ref_sc).abs().max())
        zero_ok = (
            stats["nan"] == 0
            and stats["inf"] == 0
            and (stats["max_abs"] == 0.0 if float(ref_zero.abs().max()) == 0.0 else stats["rel_l2"] < 0.015)
        )
        passed = zero_ok and idx_exact and sc_max_err < 1e-6
        print(
            f"  [{'PASS' if passed else 'FAIL'}] {tag_name} (K={LONGCAT_MOE_TOPK}, D={LONGCAT_HIDDEN_SIZE}): "
            f"rel_l2={stats['rel_l2']:.6f} max_abs={stats['max_abs']:.6f} "
            f"idx_exact={idx_exact} sc_err={sc_max_err:.2e}"
        )
        if not idx_exact:
            bad = (idx_d.cpu() != ref_idx).nonzero()[0].tolist()
            print(
                f"      first idx mismatch at {bad}: got={int(idx_d.cpu()[bad[0], bad[1]])} "
                f"expected={int(ref_idx[bad[0], bad[1]])}"
            )
        ok &= passed

    # Async burst stress for zero_experts_compute_identity_triton
    burst_ok = 0
    burst_h, burst_idx, burst_sc = _make_zero_expert_case(8, "mixed")
    ref_bz, ref_bi, ref_bs = ref_zero_experts_identity(
        burst_idx, burst_sc, burst_h, LONGCAT_NUM_ROUTED_EXPERTS, identity_mask_value=-1
    )
    h_bd = burst_h.to(device)
    idx_list, sc_list, out_list = [], [], []
    for _ in range(repeats):
        id_t = burst_idx.to(device)
        sc_t = burst_sc.to(device)
        o_t = zero_experts_compute_identity_triton(
            expert_indices=id_t,
            expert_scales=sc_t,
            num_experts=LONGCAT_NUM_ROUTED_EXPERTS,
            zero_expert_type="identity",
            hidden_states=h_bd,
            identity_mask_value=-1,
        )
        idx_list.append(id_t)
        sc_list.append(sc_t)
        out_list.append(o_t)
    torch.npu.synchronize()
    for id_t, sc_t, o_t in zip(idx_list, sc_list, out_list):
        st = compare_tensors(o_t, ref_bz)
        if (
            st["nan"] == 0
            and st["inf"] == 0
            and st["rel_l2"] < 0.015
            and torch.equal(id_t.cpu(), ref_bi)
            and float((sc_t.cpu() - ref_bs).abs().max()) < 1e-6
        ):
            burst_ok += 1
    passed = burst_ok == repeats
    print(f"  [{'PASS' if passed else 'FAIL'}] zero_exp_async_burst s=8 ({burst_ok}/{repeats} passed)")
    ok &= passed

    # 5B. fused_split_qk_norm vs CPU FP32 ref and unfused npu_rms_norm
    qw_cpu = (1.0 + 0.3 * torch.randn((LONGCAT_Q_LORA_RANK,), generator=gen)).to(torch.bfloat16)
    kvw_cpu = (1.0 + 0.3 * torch.randn((LONGCAT_KV_LORA_RANK,), generator=gen)).to(torch.bfloat16)
    q_norm_holder = _SimpleRMSNormHolder(qw_cpu.to(device), LONGCAT_RMS_NORM_EPS)
    kv_norm_holder = _SimpleRMSNormHolder(kvw_cpu.to(device), LONGCAT_RMS_NORM_EPS)
    total_qkv = LONGCAT_Q_LORA_RANK + LONGCAT_KV_LORA_RANK + LONGCAT_QK_ROPE_DIM

    for t_tok, scale in [(1, 1.0), (4, 1.0), (8, 20.0), (64, 1.0), (512, 20.0)]:
        x_cpu = (torch.randn((t_tok, total_qkv), generator=gen) * scale).to(torch.bfloat16)
        ref_q, ref_kn, ref_kp = ref_split_qk_norm(
            x_cpu, qw_cpu, kvw_cpu, LONGCAT_Q_LORA_RANK, LONGCAT_KV_LORA_RANK, LONGCAT_QK_ROPE_DIM, LONGCAT_RMS_NORM_EPS
        )
        x_d = x_cpu.to(device)
        got_q, got_kn, got_kp = fused_split_qk_norm(
            x_d,
            q_norm_holder,
            kv_norm_holder,
            LONGCAT_Q_LORA_RANK,
            LONGCAT_KV_LORA_RANK,
            LONGCAT_QK_ROPE_DIM,
            eps=LONGCAT_RMS_NORM_EPS,
        )
        # Unfused NPU RMSNorm path
        q_raw_d, lat_d = x_d.split([LONGCAT_Q_LORA_RANK, LONGCAT_KV_LORA_RANK + LONGCAT_QK_ROPE_DIM], dim=-1)
        unf_q = torch_npu.npu_rms_norm(q_raw_d.contiguous(), q_norm_holder.weight, LONGCAT_RMS_NORM_EPS)[0]
        unf_kn = torch_npu.npu_rms_norm(
            lat_d[..., :LONGCAT_KV_LORA_RANK].contiguous(), kv_norm_holder.weight, LONGCAT_RMS_NORM_EPS
        )[0].unsqueeze(1)
        unf_kp = lat_d[..., LONGCAT_KV_LORA_RANK:].unsqueeze(1)
        torch.npu.synchronize()

        st_q = compare_tensors(got_q, ref_q)
        st_kn = compare_tensors(got_kn, ref_kn)
        st_kp = compare_tensors(got_kp, ref_kp)
        vs_unf_q = compare_tensors(got_q, unf_q)
        vs_unf_kn = compare_tensors(got_kn, unf_kn)
        kp_exact = torch.equal(got_kp.cpu(), unf_kp.cpu())
        passed = (
            st_q["nan"] == 0
            and st_q["inf"] == 0
            and st_kn["nan"] == 0
            and st_kn["inf"] == 0
            and st_kp["nan"] == 0
            and st_kp["inf"] == 0
            and st_q["rel_l2"] < 0.015
            and st_kn["rel_l2"] < 0.015
            and kp_exact
        )
        print(
            f"  [{'PASS' if passed else 'FAIL'}] fused_split_qk_norm T={t_tok} scale={scale}: "
            f"q_rel={st_q['rel_l2']:.6f} (vs_unf={vs_unf_q['rel_l2']:.6f}) "
            f"kn_rel={st_kn['rel_l2']:.6f} (vs_unf={vs_unf_kn['rel_l2']:.6f}) kp_exact={kp_exact}"
        )
        ok &= passed

    # 5C. torch_npu.npu_transpose_batchmatmul (MLA q_nope@w_kc and attn_out@w_vc)
    w_kc_cpu = (torch.randn((LONGCAT_SFA_LOCAL_HEADS, LONGCAT_QK_NOPE_DIM, LONGCAT_KV_LORA_RANK), generator=gen) * 0.1).to(
        torch.bfloat16
    )
    w_vc_cpu = (torch.randn((LONGCAT_SFA_LOCAL_HEADS, LONGCAT_KV_LORA_RANK, LONGCAT_V_HEAD_DIM), generator=gen) * 0.1).to(
        torch.bfloat16
    )
    w_kc_d = w_kc_cpu.to(device)
    w_vc_d = w_vc_cpu.to(device)
    for t_tok in (1, 4, 8, 64, 512):
        qn_cpu = (torch.randn((t_tok, LONGCAT_SFA_LOCAL_HEADS, LONGCAT_QK_NOPE_DIM), generator=gen) * 0.5).to(
            torch.bfloat16
        )
        ao_cpu = (torch.randn((t_tok, LONGCAT_SFA_LOCAL_HEADS, LONGCAT_KV_LORA_RANK), generator=gen) * 0.5).to(
            torch.bfloat16
        )
        ref_kc = torch.bmm(qn_cpu.float().transpose(0, 1), w_kc_cpu.float()).transpose(0, 1)
        ref_vc = torch.bmm(ao_cpu.float().transpose(0, 1), w_vc_cpu.float()).transpose(0, 1)

        got_kc = torch_npu.npu_transpose_batchmatmul(
            qn_cpu.to(device), w_kc_d, perm_x1=(1, 0, 2), perm_x2=(0, 1, 2), perm_y=(1, 0, 2)
        )
        got_vc = torch_npu.npu_transpose_batchmatmul(
            ao_cpu.to(device), w_vc_d, perm_x1=(1, 0, 2), perm_x2=(0, 1, 2), perm_y=(1, 0, 2)
        )
        torch.npu.synchronize()
        st_kc = compare_tensors(got_kc, ref_kc)
        st_vc = compare_tensors(got_vc, ref_vc)
        passed = (
            st_kc["nan"] == 0
            and st_kc["inf"] == 0
            and st_vc["nan"] == 0
            and st_vc["inf"] == 0
            and st_kc["rel_l2"] < 0.015
            and st_vc["rel_l2"] < 0.015
        )
        print(
            f"  [{'PASS' if passed else 'FAIL'}] npu_transpose_batchmatmul T={t_tok}: "
            f"w_kc rel_l2={st_kc['rel_l2']:.6f} cos={st_kc['cos']:.6f} | "
            f"w_vc rel_l2={st_vc['rel_l2']:.6f} cos={st_vc['cos']:.6f}"
        )
        ok &= passed

    # 5D. DeepseekScalingRotaryEmbedding (deepseek_yarn, is_neox_style=False, positions up to 262143)
    rope = DeepseekScalingRotaryEmbedding(
        head_size=LONGCAT_QK_ROPE_DIM,
        rotary_dim=LONGCAT_QK_ROPE_DIM,
        max_position_embeddings=LONGCAT_ROPE_SCALING["original_max_position_embeddings"],
        base=LONGCAT_ROPE_THETA,
        is_neox_style=False,
        scaling_factor=LONGCAT_ROPE_SCALING["factor"],
        dtype=torch.bfloat16,
        beta_fast=LONGCAT_ROPE_SCALING["beta_fast"],
        beta_slow=LONGCAT_ROPE_SCALING["beta_slow"],
        mscale=LONGCAT_ROPE_SCALING["mscale"],
        mscale_all_dim=LONGCAT_ROPE_SCALING["mscale_all_dim"],
        device=str(device),
    )
    pos_list = [0, 1, 15, 2047, 8191, 8192, 16384, 32768, 65536, 131071, 262143]
    pos_d = torch.tensor(pos_list, dtype=torch.int64, device=device)
    q_pe_cpu = (torch.randn((len(pos_list), LONGCAT_SFA_LOCAL_HEADS, LONGCAT_QK_ROPE_DIM), generator=gen) * 0.5).to(
        torch.bfloat16
    )
    k_pe_cpu = (torch.randn((len(pos_list), 1, LONGCAT_QK_ROPE_DIM), generator=gen) * 0.5).to(torch.bfloat16)

    q_npu, k_npu = rope.forward_npu(pos_d, q_pe_cpu.to(device), k_pe_cpu.to(device))
    q_nat, k_nat = rope.forward_native(pos_d, q_pe_cpu.to(device), k_pe_cpu.to(device))
    torch.npu.synchronize()

    # npu_interleave_rope emits half-layout for interleaved inputs; check both direct and half->interleaved.
    st_q_direct = compare_tensors(q_npu, q_nat)
    st_q_perm = compare_tensors(_half_to_interleaved(q_npu.cpu()), q_nat.cpu())
    st_k_direct = compare_tensors(k_npu, k_nat)
    st_k_perm = compare_tensors(_half_to_interleaved(k_npu.cpu()), k_nat.cpu())
    use_perm = st_q_perm["rel_l2"] < st_q_direct["rel_l2"]
    st_q_best = st_q_perm if use_perm else st_q_direct
    st_k_best = st_k_perm if use_perm else st_k_direct
    layout_tag = "half_output" if use_perm else "interleaved_output"

    # Also verify pairwise attention dot-product Q_pe @ K_pe^T invariance across all positions.
    dot_npu = torch.einsum("thd,skd->thks", q_npu.cpu().float(), k_npu.cpu().float())
    dot_nat = torch.einsum("thd,skd->thks", q_nat.cpu().float(), k_nat.cpu().float())
    st_dot = compare_tensors(dot_npu, dot_nat)
    passed = (
        st_q_best["nan"] == 0
        and st_q_best["inf"] == 0
        and st_k_best["nan"] == 0
        and st_k_best["inf"] == 0
        and st_q_best["rel_l2"] < 0.015
        and st_k_best["rel_l2"] < 0.015
        and st_dot["rel_l2"] < 0.015
    )
    print(
        f"  [{'PASS' if passed else 'FAIL'}] deepseek_yarn_rope (pos 0..262143, {layout_tag}): "
        f"q_rel={st_q_best['rel_l2']:.6f} k_rel={st_k_best['rel_l2']:.6f} "
        f"dot_rel={st_dot['rel_l2']:.6f} dot_cos={st_dot['cos']:.6f}"
    )
    ok &= passed

    return ok


# ---------------------------------------------------------------------------
# CPU self-test (verifies reference & checker logic without NPU)
# ---------------------------------------------------------------------------


def run_cpu_selftest() -> int:
    print("[CPU SELFTEST] Verifying reference calculations and mismatch detectors...")
    gen = torch.Generator(device="cpu").manual_seed(7)

    # 1. Indexer checker must pass exact topk and catch missing local-window tokens.
    q = torch.randint(-4, 5, (4, 8, 128), generator=gen).to(torch.bfloat16) / 4
    k = torch.randint(-4, 5, (34, 128, 1, 128), generator=gen).to(torch.bfloat16) / 4
    w = torch.randint(-4, 5, (4, 8), generator=gen).float() / 8
    bt = torch.arange(34, dtype=torch.int32)[None, :]
    ref_rows = ref_mlp_lightning_indexer_scores(q, k, w, [4], [4098], bt, 16, 1024)
    good = torch.stack([r[2].topk(2048).indices.to(torch.int32) for r in ref_rows], dim=0)[:, None, :]
    assert verify_indexer_output(good, ref_rows, 2048, 16, 1024) is None

    # Simulate ProcessLD dropping the tail core -> must trigger MISSING local window.
    bad = good.clone()
    bad[0, 0, bad[0, 0] >= 3584] = 100
    msg = verify_indexer_output(bad, ref_rows, 2048, 16, 1024)
    assert msg is not None and ("duplicate" in msg or "MISSING local window" in msg), msg

    # 2. OE reference self-check.
    oe_w, oe_m, oe_s = make_oe_tables()
    ctx = torch.tensor([[-1, -1, 10, 20, 30], [5, 5, 5, 5, 5]], dtype=torch.int32)
    ng = ref_compute_n_gram_ids(oe_w, oe_m, oe_s, ctx)
    expected_n_grams = (LONGCAT_OE_N - 1) * LONGCAT_OE_K
    assert ng.shape == (2, expected_n_grams) and ng.dtype == torch.int32, (
        f"unexpected ng shape/dtype: {ng.shape}/{ng.dtype}"
    )
    assert (ng >= 0).all()

    # 3. SFA reference & int32 cumsum self-check.
    cu_q = torch.tensor([4, 4], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    assert cu_q.dtype == torch.int32 and cu_q.tolist() == [4, 8]
    qn = torch.randn((2, 4, 512), generator=gen).to(torch.bfloat16)
    qp = torch.randn((2, 4, 64), generator=gen).to(torch.bfloat16)
    kn = torch.randn((2, 128, 1, 512), generator=gen).to(torch.bfloat16)
    kp = torch.randn((2, 128, 1, 64), generator=gen).to(torch.bfloat16)
    si = torch.full((2, 1, 128), -1, dtype=torch.int32)
    si[:, 0, :64] = torch.arange(64, dtype=torch.int32)
    sfa_out = ref_sparse_flash_attention(qn, qp, kn, kp, si, torch.tensor([[0, 1]], dtype=torch.int32), [2], [150], 0.07)
    assert sfa_out.shape == (2, 4, 512) and torch.isfinite(sfa_out).all()

    # 4. Extra suite references (zero_experts + split_qk_norm + rope layout permutation).
    h = torch.ones((2, 16), dtype=torch.bfloat16) * 2.0
    idx = torch.tensor(
        [
            [0, 1, 768, 769, 2, 3, 4, 5, 6, 7, 8, 9],
            [768, 769, 770, 771, 772, 773, 774, 775, 776, 777, 778, 779],
        ],
        dtype=torch.int32,
    )
    sc = torch.full((2, 12), 0.5, dtype=torch.float32)
    zr, oi, os_ = ref_zero_experts_identity(idx, sc, h, 768, identity_mask_value=-1)
    assert torch.allclose(zr[0].float(), torch.full((16,), 2.0))
    assert torch.allclose(zr[1].float(), torch.full((16,), 12.0))
    assert oi[0, 2].item() == -1 and oi[0, 3].item() == -1
    assert oi[1, 0].item() == 0 and (oi[1, 1:] == -1).all()
    assert os_[0, 2].item() == 0.0 and (os_[1] == 0.0).all()

    fq = torch.randn((2, 2112), generator=gen).to(torch.bfloat16)
    rq, rkn, rkp = ref_split_qk_norm(fq, torch.ones(1536), torch.ones(512), 1536, 512, 64, 1e-5)
    assert rq.shape == (2, 1536) and rkn.shape == (2, 1, 512) and rkp.shape == (2, 1, 64)
    x_perm = torch.arange(12, dtype=torch.float32)
    assert torch.equal(_half_to_interleaved(_interleaved_to_half(x_perm)), x_perm)

    print("[CPU SELFTEST] PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="Logical NPU device index")
    parser.add_argument(
        "--suite",
        nargs="+",
        default=["all"],
        choices=["all", "indexer", "oe", "sfa", "fp8", "extra"],
        help="Which operator suites to run",
    )
    parser.add_argument("--repeats", type=int, default=64, help="Repeat count for stress tests")
    parser.add_argument("--cpu-selftest", action="store_true", help="Run CPU self-test only")
    args = parser.parse_args()

    if args.cpu_selftest:
        return run_cpu_selftest()

    import sgl_kernel_npu  # noqa: F401
    import torch_npu  # noqa: F401

    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    suites = ["indexer", "oe", "sfa", "fp8", "extra"] if "all" in args.suite else args.suite

    all_ok = True
    for s in suites:
        try:
            if s == "indexer":
                all_ok &= run_indexer_suite(device, args.repeats)
            elif s == "oe":
                all_ok &= run_oe_suite(device, args.repeats)
            elif s == "sfa":
                all_ok &= run_sfa_suite(device)
            elif s == "fp8":
                all_ok &= run_fp8_suite(device)
            elif s == "extra":
                all_ok &= run_extra_suite(device, args.repeats)
        except Exception:
            print(f"  [ERROR] Suite {s} raised an exception:")
            traceback.print_exc()
            all_ok = False

    print("\n" + "=" * 72)
    print(f"OVERALL: {'PASS' if all_ok else 'FAIL'}")
    print("=" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
