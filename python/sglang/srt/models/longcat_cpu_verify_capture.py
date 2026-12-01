"""Env-gated activation & KV-cache snapshot capture for LongCat-2.0 CPU FP32 verification.

Enabled only when ``SGLANG_LONGCAT_CPU_VERIFY_DIR`` is set to a non-empty path.
Zero overhead when disabled; automatically skips CUDA/ACL graph capture so graph
capture and replay remain unaffected.
"""

from __future__ import annotations

import contextvars
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger(__name__)

_OUT_DIR_STR = os.environ.get("SGLANG_LONGCAT_CPU_VERIFY_DIR", "").strip()
ENABLED = bool(_OUT_DIR_STR)
_MAX_STEPS = int(os.environ.get("SGLANG_LONGCAT_CPU_VERIFY_MAX_STEPS", "12"))
_TAIL_TOKENS = int(os.environ.get("SGLANG_LONGCAT_CPU_VERIFY_TAIL_TOKENS", "4"))
_MIN_SEQ_LEN = int(os.environ.get("SGLANG_LONGCAT_CPU_VERIFY_MIN_SEQ_LEN", "0"))
_KV_MAX_LEN = int(os.environ.get("SGLANG_LONGCAT_CPU_VERIFY_KV_MAX_LEN", "16384"))
_ALL_RANKS = os.environ.get("SGLANG_LONGCAT_CPU_VERIFY_ALL_RANKS", "0") == "1"

ACTIVE: contextvars.ContextVar[Optional["StepCapture"]] = contextvars.ContextVar(
    "longcat_cpu_verify_active", default=None
)
_STEP_COUNTER = 0


def _is_capturing_graph() -> bool:
    try:
        from sglang.srt.model_executor.runner import get_is_capture_mode

        if get_is_capture_mode():
            return True
    except Exception:
        pass
    try:
        if hasattr(torch, "npu") and hasattr(torch.npu, "is_current_stream_capturing"):
            if torch.npu.is_current_stream_capturing():
                return True
    except Exception:
        pass
    try:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return True
    except Exception:
        pass
    return False


def _get_rank_info() -> tuple[int, int, int]:
    try:
        from sglang.srt.runtime_context import get_parallel

        p = get_parallel()
        return int(p.tp_rank), int(p.tp_size), int(getattr(p, "ep_size", 1))
    except Exception:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank(), torch.distributed.get_world_size(), 1
        return 0, 1, 1


def _extract_req0_kv_and_oe(forward_batch, num_layers: int) -> Dict[str, Any]:
    """Snapshot req 0's logical KV cache and OE history on device (moved to CPU on finish)."""
    out: Dict[str, Any] = {}
    try:
        if forward_batch.req_pool_indices is None or forward_batch.req_pool_indices.numel() == 0:
            return out
        req0_idx = int(forward_batch.req_pool_indices[0].item())
        seq_lens = forward_batch.seq_lens
        if seq_lens is None or seq_lens.numel() == 0:
            return out
        req0_len = int(seq_lens[0].item())
        if forward_batch.forward_mode.is_target_verify() and forward_batch.spec_info is not None:
            req0_len += int(getattr(forward_batch.spec_info, "draft_token_num", 0))
        out["req0_pool_idx"] = req0_idx
        out["req0_seq_len"] = req0_len
        if req0_len <= 0 or req0_len > _KV_MAX_LEN:
            return out

        if forward_batch.ngram_embedding_info is not None:
            table = forward_batch.ngram_embedding_info.token_table
            if table is not None and req0_idx < table.shape[0]:
                out["oe_history"] = table[req0_idx, :req0_len].detach().clone()

        from sglang.srt.model_executor.forward_context import (
            get_req_to_token_pool,
            get_token_to_kv_pool,
        )

        req_to_token = get_req_to_token_pool().req_to_token
        slots = req_to_token[req0_idx, :req0_len].long()
        pool = get_token_to_kv_pool()
        kv_layers: Dict[str, Dict[str, torch.Tensor]] = {}
        for attn_lid in range(num_layers * 2):
            k_buf = pool.get_key_buffer(attn_lid)
            k_flat = k_buf.reshape(-1, k_buf.shape[-1])
            k_seq = k_flat[slots]
            entry: Dict[str, torch.Tensor] = {}
            if k_seq.shape[-1] >= 576:
                entry["k_nope"] = k_seq[:, :512].detach().clone()
                entry["k_pe"] = k_seq[:, 512:576].detach().clone()
            else:
                entry["k_nope"] = k_seq[:, :512].detach().clone()
                try:
                    v_buf = pool.get_value_buffer(attn_lid)
                    v_flat = v_buf.reshape(-1, v_buf.shape[-1])
                    entry["k_pe"] = v_flat[slots, :64].detach().clone()
                except Exception:
                    pass
            if attn_lid % 2 == 0:
                try:
                    idx_buf = pool.get_index_k_buffer(attn_lid)
                    idx_flat = idx_buf.reshape(-1, idx_buf.shape[-1])
                    entry["index_k"] = idx_flat[slots].detach().clone()
                except Exception:
                    pass
            kv_layers[str(attn_lid)] = entry
        out["kv_layers"] = kv_layers
    except Exception as exc:
        logger.warning("longcat_cpu_verify_capture: KV/OE snapshot skipped: %s", exc)
    return out


class StepCapture:
    """Collects tail-token activations for one target forward pass.

    Every TP rank instantiates a ``StepCapture`` in lockstep so collective hooks
    such as ``residual_batch.snapshot()`` execute identically across all ranks;
    only ranks with ``should_save=True`` (rank 0 by default) retain tensors and
    write ``.pt`` files to disk.
    """

    def __init__(
        self,
        step: int,
        rank: int,
        tp_size: int,
        ep_size: int,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        num_layers: int,
        should_save: bool,
    ) -> None:
        self.step = step
        self.rank = rank
        self.tp_size = tp_size
        self.ep_size = ep_size
        self._should_save = should_save
        self.mode = str(forward_batch.forward_mode)
        self.num_tokens = int(input_ids.numel())
        q, rem = divmod(self.num_tokens, max(tp_size, 1))
        self.rank_row_start = rank * q + min(rank, rem)
        self.rank_row_len = q + (1 if rank < rem else 0)
        self.local_sample_end = self.rank_row_len
        self.local_sample_start = max(0, self.local_sample_end - _TAIL_TOKENS)
        self.sample_start = self.rank_row_start + self.local_sample_start
        self.sample_end = self.rank_row_start + self.local_sample_end
        self.tail_start = self.sample_start
        self.num_layers = num_layers
        self.layer = -1

        self.tensors: Dict[str, torch.Tensor] = {}
        self.scalars: Dict[str, Any] = {}
        self._forward_batch = forward_batch
        if should_save:
            self.input_ids = input_ids.detach().clone()
            self.positions = positions.detach().clone()
            self.seq_lens = (
                forward_batch.seq_lens.detach().clone()
                if forward_batch.seq_lens is not None
                else None
            )
        else:
            self.input_ids = None
            self.positions = None
            self.seq_lens = None

    def _slice_tensor(self, tensor: torch.Tensor, full_rows: bool = False) -> torch.Tensor:
        t = tensor.detach()
        if full_rows:
            return t.clone()
        if t.ndim >= 1:
            n = t.shape[0]
            if n == self.num_tokens:
                return t[self.sample_start : self.sample_end].clone()
            if n == self.rank_row_len and self.rank_row_len > 0:
                return t[self.local_sample_start : self.local_sample_end].clone()
            if n > _TAIL_TOKENS:
                return t[-_TAIL_TOKENS:].clone()
        return t.clone()

    def save(self, name: str, tensor: Optional[torch.Tensor], *, full_rows: bool = False) -> None:
        if not self._should_save or tensor is None:
            return
        key = f"L{self.layer}.{name}" if self.layer >= 0 and not name.startswith(("embed.", "model.", "lm_head.", "L")) else name
        self.tensors[key] = self._slice_tensor(tensor, full_rows=full_rows)

    def save_scalar(self, name: str, value: Any) -> None:
        if not self._should_save:
            return
        key = f"L{self.layer}.{name}" if self.layer >= 0 and not name.startswith("L") else name
        self.scalars[key] = value

    def flush(self) -> Optional[Path]:
        if not self._should_save:
            return None
        kv_oe = _extract_req0_kv_and_oe(self._forward_batch, self.num_layers)
        out_dir = Path(_OUT_DIR_STR)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "meta": {
                "step": self.step,
                "rank": self.rank,
                "tp_size": self.tp_size,
                "ep_size": self.ep_size,
                "mode": self.mode,
                "num_tokens": self.num_tokens,
                "tail_start": self.tail_start,
                "sample_start": self.sample_start,
                "sample_end": self.sample_end,
                "rank_row_start": self.rank_row_start,
                "rank_row_len": self.rank_row_len,
                "num_layers": self.num_layers,
                "scalars": self.scalars,
                "req0_pool_idx": kv_oe.get("req0_pool_idx"),
                "req0_seq_len": kv_oe.get("req0_seq_len"),
            },
            "input_ids": self.input_ids.cpu(),
            "positions": self.positions.cpu(),
            "seq_lens": self.seq_lens.cpu() if self.seq_lens is not None else None,
            "oe_history": kv_oe["oe_history"].cpu() if "oe_history" in kv_oe else None,
            "kv_layers": {
                lid: {k: v.cpu() for k, v in d.items()}
                for lid, d in kv_oe.get("kv_layers", {}).items()
            },
            "tensors": {k: v.cpu() for k, v in self.tensors.items()},
        }
        mode_tag = self.mode.split(".")[-1].lower()
        out_path = out_dir / f"step_{self.step:04d}_rank{self.rank}_{mode_tag}_T{self.num_tokens}.pt"
        torch.save(payload, out_path)
        logger.info(
            "LONGCAT_CPU_VERIFY saved %s (mode=%s T=%d sample=%d..%d req0_len=%s kv_layers=%d tensors=%d)",
            out_path,
            self.mode,
            self.num_tokens,
            self.sample_start,
            self.sample_end,
            kv_oe.get("req0_seq_len"),
            len(kv_oe.get("kv_layers", {})),
            len(self.tensors),
        )
        return out_path


def begin_step(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    forward_batch,
    num_layers: int,
) -> Optional[tuple[StepCapture, contextvars.Token]]:
    global _STEP_COUNTER
    if not ENABLED or _is_capturing_graph():
        return None
    if forward_batch.forward_mode.is_idle() or input_ids.numel() == 0:
        return None
    rank, tp_size, ep_size = _get_rank_info()
    if _STEP_COUNTER >= _MAX_STEPS:
        return None
    if _MIN_SEQ_LEN > 0 and forward_batch.seq_lens is not None and forward_batch.seq_lens.numel() > 0:
        cur_max = int(forward_batch.seq_lens.max().item())
        if cur_max < _MIN_SEQ_LEN:
            return None
    step = _STEP_COUNTER
    _STEP_COUNTER += 1
    should_save = _ALL_RANKS or rank == 0
    cap = StepCapture(
        step,
        rank,
        tp_size,
        ep_size,
        input_ids,
        positions,
        forward_batch,
        num_layers,
        should_save=should_save,
    )
    token = ACTIVE.set(cap)
    return cap, token


def end_step(
    handle: Optional[tuple[StepCapture, contextvars.Token]], *, flush: bool = True
) -> None:
    if handle is None:
        return
    cap, token = handle
    try:
        if flush:
            cap.flush()
    finally:
        ACTIVE.reset(token)


def tap(name: str, tensor: Optional[torch.Tensor], *, full_rows: bool = False) -> None:
    cap = ACTIVE.get()
    if cap is not None:
        cap.save(name, tensor, full_rows=full_rows)


def tap_scalar(name: str, value: Any) -> None:
    cap = ACTIVE.get()
    if cap is not None:
        cap.save_scalar(name, value)
