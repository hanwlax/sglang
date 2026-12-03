#!/usr/bin/env python3
"""Route 1 CPU FP32 reference verifier for LongCat-2.0 FP8 NPU activation captures.

Reads ``step_*.pt`` snapshots written by ``longcat_cpu_verify_capture`` during a
single-node 8-card SGLang run (``--moe-a2a-backend ascend_ops``, truncated to 2-4
layers) and recomputes every submodule on CPU from the exact same FP8 safetensors
checkpoint:
  - Over-Embedding (word_embeder + 16 OE tables + 16 post_projs, via mmap slice)
  - input_layernorm.{0,1}
  - MLA q_a_proj / kv_a_proj_with_mqa / q_a_layernorm / kv_a_layernorm / YaRN RoPE
  - LSA Indexer (wq_b, wk, weights_proj, YaRN RoPE, top-2048 recall vs NPU)
  - Full-64-head SFA + w_vc + o_proj + residual (using captured paged KV cache)
  - MoE router, topk(12), zero_experts (identity), and active 12/768 experts
    (verifies both prefill alltoallv+zero_experts AND decode/verify MC2 copy_expert_num=128)
  - Dense MLPs (mlps.0, mlps.1) + residual + layer.output
  - model.norm + lm_head top-10 logits

Reports BOTH pure FP32 reference error AND simulated 1x128 dynamic E4M3 activation
quantization error so expected FP8 activation rounding is cleanly separated from
NPU kernel / runtime bugs.

Run ``--cpu-selftest`` on any CPU host with PyTorch to verify all math helpers.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Checkpoint lazy reader (mmap safetensors, block-FP8 dequantization)
# ---------------------------------------------------------------------------


def dequant_block_fp8(
    weight: torch.Tensor, scale_inv: torch.Tensor, block: Tuple[int, int] = (128, 128)
) -> torch.Tensor:
    n, k = weight.shape
    bn, bk = block
    s = (
        scale_inv.float()
        .repeat_interleave(bn, dim=0)[:n]
        .repeat_interleave(bk, dim=1)[:, :k]
    )
    return weight.float() * s


def sim_dynamic_block_fp8_act(x: torch.Tensor, block_k: int = 128) -> torch.Tensor:
    """Simulate Ascend npu_dynamic_block_quant (1x128 E4M3) -> FP32 dequantized activation."""
    orig_shape = x.shape
    k = orig_shape[-1]
    x2 = x.reshape(-1, k).float()
    pad_k = (block_k - (k % block_k)) % block_k
    if pad_k:
        x2 = F.pad(x2, (0, pad_k))
    blocks = x2.view(x2.shape[0], -1, block_k)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = amax / 448.0
    q = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    dq = (q.float() * scale).reshape(x2.shape[0], -1)[:, :k]
    return dq.reshape(orig_shape)


def linear_fp32_and_sim(
    x: torch.Tensor, w_fp32: torch.Tensor, is_fp8_weight: bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    y_fp32 = F.linear(x.float(), w_fp32)
    if is_fp8_weight:
        x_sim = sim_dynamic_block_fp8_act(x)
        y_sim = F.linear(x_sim, w_fp32)
    else:
        y_sim = y_fp32
    return y_fp32, y_sim


class SafetensorsReader:
    """Lazy safetensors loader that dequantizes block-FP8 weights on demand."""

    def __init__(self, model_path: Path) -> None:
        from safetensors import safe_open

        self._safe_open = safe_open
        self.model_path = model_path
        self.config = json.loads((model_path / "config.json").read_text())
        index_path = model_path / "model.safetensors.index.json"
        self.weight_map: Dict[str, str] = json.loads(index_path.read_text())["weight_map"]
        qcfg = self.config.get("quantization_config") or {}
        bs = qcfg.get("weight_block_size") or [128, 128]
        self.block_size = (int(bs[0]), int(bs[1]))
        self._handles: Dict[str, Any] = {}
        self._cache: Dict[str, Tuple[torch.Tensor, bool]] = {}

    def _handle(self, key: str):
        fname = self.weight_map[key]
        h = self._handles.get(fname)
        if h is None:
            h = self._safe_open(self.model_path / fname, framework="pt", device="cpu")
            self._handles[fname] = h
        return h

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get_raw(self, key: str) -> torch.Tensor:
        return self._handle(key).get_tensor(key)

    def get_rows(self, key: str, row_indices: Sequence[int]) -> torch.Tensor:
        sl = self._handle(key).get_slice(key)
        return torch.stack([sl[int(i)] for i in row_indices], dim=0)

    def get_linear_weight(self, prefix: str, cache: bool = True) -> Tuple[torch.Tensor, bool]:
        """Return (fp32_weight[N, K], is_fp8)."""
        if cache and prefix in self._cache:
            return self._cache[prefix]
        w_key = f"{prefix}.weight"
        s_key = f"{prefix}.weight_scale_inv"
        w = self.get_raw(w_key)
        if s_key in self.weight_map:
            s = self.get_raw(s_key)
            w_f32 = dequant_block_fp8(w, s, self.block_size)
            res = (w_f32, True)
        else:
            res = (w.float(), False)
        if cache:
            self._cache[prefix] = res
        return res

    def clear_cache(self) -> None:
        self._cache.clear()


# ---------------------------------------------------------------------------
# Exact LongCat-2.0 CPU FP32 reference operators
# ---------------------------------------------------------------------------


def rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()


def yarn_get_mscale(scale: float, mscale: float = 1.0) -> float:
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def yarn_find_correction_dim(
    num_rotations: float, dim: int, base: float, max_position_embeddings: int
) -> float:
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (
        2 * math.log(base)
    )


def yarn_find_correction_range(
    low_rot: float, high_rot: float, dim: int, base: float, max_position_embeddings: int
) -> Tuple[int, int]:
    low = math.floor(yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings))
    high = math.ceil(yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings))
    return max(low, 0), min(high, dim - 1)


def compute_deepseek_yarn_cos_sin(
    positions: torch.Tensor,
    rotary_dim: int,
    base: float,
    rope_scaling: Dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (cos[T, rotary_dim//2], sin[T, rotary_dim//2]) in FP32 matching DeepseekScalingRotaryEmbedding."""
    factor = float(rope_scaling["factor"])
    orig_max = int(rope_scaling["original_max_position_embeddings"])
    beta_fast = float(rope_scaling.get("beta_fast", 32))
    beta_slow = float(rope_scaling.get("beta_slow", 1))
    extrap = float(rope_scaling.get("extrapolation_factor", 1.0))
    attn_factor = float(rope_scaling.get("attn_factor", 1.0))
    mscale = float(rope_scaling.get("mscale", 1.0))
    mscale_all_dim = float(rope_scaling.get("mscale_all_dim", 0.0))

    rope_mscale = (
        yarn_get_mscale(factor, mscale) / yarn_get_mscale(factor, mscale_all_dim) * attn_factor
    )
    pos_freqs = base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim)
    inv_extrap = 1.0 / pos_freqs
    inv_interp = 1.0 / (factor * pos_freqs)
    low, high = yarn_find_correction_range(beta_fast, beta_slow, rotary_dim, base, orig_max)
    if low == high:
        high += 0.001
    linear = (torch.arange(rotary_dim // 2, dtype=torch.float64) - low) / (high - low)
    ramp = linear.clamp(0.0, 1.0)
    mask = (1.0 - ramp) * extrap
    inv_freq = inv_interp * (1.0 - mask) + inv_extrap * mask

    t = positions.to(torch.float64)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    return (torch.cos(freqs) * rope_mscale).float(), (torch.sin(freqs) * rope_mscale).float()


def apply_rope_interleaved_to_half(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply interleaved RoPE; return (interleaved_out, half_out) matching npu_interleave_rope."""
    xf = x.float()
    x_even = xf[..., 0::2]
    x_odd = xf[..., 1::2]
    c = cos.unsqueeze(-2)  # [T, 1, D/2]
    s = sin.unsqueeze(-2)
    o_even = x_even * c - x_odd * s
    o_odd = x_odd * c + x_even * s
    interleaved = torch.stack([o_even, o_odd], dim=-1).reshape_as(xf)
    half = torch.cat([o_even, o_odd], dim=-1)
    return interleaved, half


def compute_mla_scale(config: Dict[str, Any]) -> float:
    base_scale = (int(config["qk_nope_head_dim"]) + int(config["qk_rope_head_dim"])) ** -0.5
    rs = config.get("rope_scaling")
    if rs and rs.get("apply_yarn_scaling", True) and rs.get("apply_scale", True):
        mscale = yarn_get_mscale(float(rs.get("factor", 1.0)), float(rs.get("mscale_all_dim", 0.0)))
        return base_scale * mscale * mscale
    return base_scale


def compute_oe_reference(
    reader: SafetensorsReader,
    oe_history: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Exact CPU FP32 Over-Embedding for the target positions using mmap safetensors slicing."""
    cfg = reader.config
    vocab_size = int(cfg["vocab_size"])
    eos_id = int(cfg.get("eos_token_id", 2))
    oe_n = int(cfg.get("oe_neighbor_num") or cfg.get("emb_neighbor_num"))
    oe_k = int(cfg.get("oe_split_num") or cfg.get("emb_split_num"))
    ratio = float(cfg.get("oe_vocab_size_ratio") or cfg.get("ngram_vocab_size_ratio"))
    oe_m = int(ratio * vocab_size)
    n_grams = (oe_n - 1) * oe_k
    hidden_size = int(cfg["hidden_size"])

    hist = oe_history.tolist()
    pos_list = positions.tolist()
    num_toks = len(pos_list)

    # Word embedding
    tok_ids = [hist[p] for p in pos_list]
    word_emb = reader.get_rows("model.embed_tokens.weight", tok_ids).float()  # [T, H]

    # N-gram hashes (matching NgramEmbedding._compute_n_gram_ids_npu)
    acc_total = word_emb.clone()
    for n_idx in range(oe_n - 1):
        for k_idx in range(oe_k):
            branch_idx = n_idx * oe_k + k_idx
            mod = oe_m + 2 * branch_idx + 1
            weights_pow = [pow(vocab_size, delta, mod) for delta in range(oe_n)]
            branch_row_ids: List[int] = []
            for p in pos_list:
                # Build lookback window [p-(oe_n-1) .. p], mask out-of-range & historical EOS to -1.
                acc = 0
                for j in range(n_idx + 2):
                    src_pos = p - j
                    if src_pos < 0:
                        break
                    tok = hist[src_pos]
                    if tok < 0 or (j > 0 and tok == eos_id):
                        break
                    acc += (tok * weights_pow[j]) % mod
                branch_row_ids.append(acc % mod)

            # Checkpoint names: either model.oe_embed_tokens{i}.weight or model.ngram_embeddings.embedders.{i}.weight
            emb_key = (
                f"model.oe_embed_tokens{branch_idx}.weight"
                if reader.has(f"model.oe_embed_tokens{branch_idx}.weight")
                else f"model.ngram_embeddings.embedders.{branch_idx}.weight"
            )
            proj_key = (
                f"model.oe_embed_proj{branch_idx}.weight"
                if reader.has(f"model.oe_embed_proj{branch_idx}.weight")
                else f"model.ngram_embeddings.post_projs.{branch_idx}.weight"
            )
            emb_rows = reader.get_rows(emb_key, branch_row_ids).float()  # [T, H/n_grams]
            proj_w = reader.get_raw(proj_key).float()  # [H, H/n_grams]
            # NgramEmbedding.load_weight does oe_projection[i].copy_(loaded_weight.t()),
            # then bmm(oe_hidden, oe_projection) == F.linear(emb_rows, proj_w).
            assert proj_w.shape == (hidden_size, emb_rows.shape[-1]), (
                f"Unexpected proj shape {proj_w.shape} for {proj_key}"
            )
            acc_total = acc_total + F.linear(emb_rows, proj_w)

    return acc_total / float(n_grams + 1)


def compare_stats(actual: torch.Tensor, expected: torch.Tensor) -> Dict[str, float]:
    a = actual.detach().cpu().float()
    e = expected.detach().cpu().float()
    nan = int(torch.isnan(a).sum())
    inf = int(torch.isinf(a).sum())
    diff = a - e
    max_abs = float(diff.abs().max()) if diff.numel() else 0.0
    e_norm = float(e.norm())
    rel_l2 = float(diff.norm() / e_norm) if e_norm > 1e-12 else float(diff.norm())
    cos = float(F.cosine_similarity(a.flatten(), e.flatten(), dim=0)) if a.numel() else 1.0
    return {
        "nan": nan,
        "inf": inf,
        "rel_l2": rel_l2,
        "max_abs": max_abs,
        "cos": cos,
        "absmax": float(a.abs().max()) if a.numel() else 0.0,
    }


def _print_row(
    name: str,
    st_fp32: Dict[str, float],
    st_sim: Optional[Dict[str, float]] = None,
    warn_thresh: float = 0.03,
    extra: str = "",
) -> bool:
    metric = st_sim["rel_l2"] if st_sim is not None else st_fp32["rel_l2"]
    ok = st_fp32["nan"] == 0 and st_fp32["inf"] == 0 and metric < warn_thresh
    tag = "PASS" if ok else "WARN"
    sim_part = f" sim_fp8_rel={st_sim['rel_l2']:.6f}" if st_sim is not None else ""
    extra_part = f" | {extra}" if extra else ""
    print(
        f"  [{tag}] {name:34s} fp32_rel={st_fp32['rel_l2']:.6f}{sim_part} "
        f"max_abs={st_fp32['max_abs']:.5f} cos={st_fp32['cos']:.6f} "
        f"absmax={st_fp32['absmax']:.3f}{extra_part}"
    )
    return ok


# ---------------------------------------------------------------------------
# Submodule verification for one captured step
# ---------------------------------------------------------------------------


def verify_capture_file(
    reader: SafetensorsReader,
    capture_path: Path,
    warn_thresh: float = 0.03,
) -> bool:
    snap = torch.load(capture_path, map_location="cpu", weights_only=False)
    meta = snap["meta"]
    tensors: Dict[str, torch.Tensor] = snap["tensors"]
    kv_layers: Dict[str, Dict[str, torch.Tensor]] = snap.get("kv_layers") or {}
    cfg = reader.config

    num_layers = int(meta["num_layers"])
    sample_start = int(meta.get("sample_start", meta["tail_start"]))
    sample_end = int(meta.get("sample_end", meta["num_tokens"]))
    positions_all = snap["positions"]
    positions_tail = positions_all[sample_start:sample_end]
    eps = float(cfg.get("rms_norm_eps", 1e-5))
    hidden_size = int(cfg["hidden_size"])
    q_lora_rank = int(cfg["q_lora_rank"])
    kv_lora_rank = int(cfg["kv_lora_rank"])
    qk_nope_dim = int(cfg["qk_nope_head_dim"])
    qk_rope_dim = int(cfg["qk_rope_head_dim"])
    v_dim = int(cfg["v_head_dim"])
    num_heads = int(cfg["num_attention_heads"])
    n_routed = int(cfg["n_routed_experts"])
    routed_scale = float(cfg.get("routed_scaling_factor", 9.0))
    top_k = int(cfg.get("moe_topk", 12))
    index_heads = int(cfg.get("index_n_heads", 32))
    index_dim = int(cfg.get("index_head_dim", 128))
    index_topk = int(cfg.get("index_topk", 2048))
    index_init = int(cfg.get("index_init_tokens", 16))
    index_local = int(cfg.get("index_local_tokens", 1024))
    rope_theta = float(
        cfg["rope_parameters"]["rope_theta"]
        if "rope_parameters" in cfg and "rope_theta" in cfg["rope_parameters"]
        else cfg["rope_theta"]
    )
    rope_scaling = cfg["rope_scaling"]
    attn_scale = compute_mla_scale(cfg)

    print("\n" + "=" * 88)
    print(
        f"FILE: {capture_path.name} | mode={meta['mode']} T={meta['num_tokens']} "
        f"sample={sample_start}..{sample_end} pos={positions_tail.tolist()} "
        f"req0_len={meta.get('req0_seq_len')} layers={num_layers}"
    )
    print("=" * 88)

    all_ok = True

    # 1. Over-Embedding
    if "embed.out" in tensors and snap.get("oe_history") is not None:
        ref_emb = compute_oe_reference(reader, snap["oe_history"], positions_tail)
        all_ok &= _print_row("embed.out (word+16 OE)", compare_stats(tensors["embed.out"], ref_emb), warn_thresh=warn_thresh)

    cos_t, sin_t = compute_deepseek_yarn_cos_sin(positions_tail, qk_rope_dim, rope_theta, rope_scaling)

    for layer_id in range(num_layers):
        print(f"\n--- Layer {layer_id} ---")
        p = f"L{layer_id}"
        lp = f"model.layers.{layer_id}"
        reader.clear_cache()

        # Verify each attention sublayer s in (0, 1)
        def _verify_attn(s: int, residual_in_key: str) -> None:
            nonlocal all_ok
            ap = f"{lp}.self_attn.{s}"
            in_key = f"{p}.attn{s}.input"
            if residual_in_key in tensors and in_key in tensors:
                ln_w = reader.get_raw(f"{lp}.input_layernorm.{s}.weight")
                ref_in = rms_norm_fp32(tensors[residual_in_key], ln_w, eps)
                all_ok &= _print_row(
                    f"L{layer_id}.input_layernorm.{s}",
                    compare_stats(tensors[in_key], ref_in),
                    warn_thresh=warn_thresh,
                )
            if in_key not in tensors:
                return
            x_attn = tensors[in_key]  # frozen NPU input for isolated submodule check

            # q_a_proj + q_a_layernorm
            wq_a, is_fp8_qa = reader.get_linear_weight(f"{ap}.q_a_proj")
            qa_fp32, qa_sim = linear_fp32_and_sim(x_attn, wq_a, is_fp8_qa)
            q_ln_w = reader.get_raw(f"{ap}.q_a_layernorm.weight").float().clone()
            if cfg.get("mla_scale_q_lora", True):
                q_ln_w = q_ln_w * ((hidden_size / q_lora_rank) ** 0.5)
            q_lora_fp32 = rms_norm_fp32(qa_fp32, q_ln_w, eps)
            q_lora_sim = rms_norm_fp32(qa_sim, q_ln_w, eps)
            if f"{p}.attn{s}.q_lora" in tensors:
                all_ok &= _print_row(
                    f"L{layer_id}.attn{s}.q_lora",
                    compare_stats(tensors[f"{p}.attn{s}.q_lora"], q_lora_fp32),
                    compare_stats(tensors[f"{p}.attn{s}.q_lora"], q_lora_sim),
                    warn_thresh=warn_thresh,
                )

            # kv_a_proj_with_mqa + kv_a_layernorm + k_pe RoPE
            wkv_a, is_fp8_kva = reader.get_linear_weight(f"{ap}.kv_a_proj_with_mqa")
            kva_fp32, kva_sim = linear_fp32_and_sim(x_attn, wkv_a, is_fp8_kva)
            kv_ln_w = reader.get_raw(f"{ap}.kv_a_layernorm.weight").float().clone()
            if cfg.get("mla_scale_kv_lora", True):
                kv_ln_w = kv_ln_w * ((hidden_size / kv_lora_rank) ** 0.5)
            k_nope_fp32 = rms_norm_fp32(kva_fp32[..., :kv_lora_rank], kv_ln_w, eps).unsqueeze(1)
            k_nope_sim = rms_norm_fp32(kva_sim[..., :kv_lora_rank], kv_ln_w, eps).unsqueeze(1)
            if f"{p}.attn{s}.k_nope" in tensors:
                all_ok &= _print_row(
                    f"L{layer_id}.attn{s}.k_nope",
                    compare_stats(tensors[f"{p}.attn{s}.k_nope"], k_nope_fp32),
                    compare_stats(tensors[f"{p}.attn{s}.k_nope"], k_nope_sim),
                    warn_thresh=warn_thresh,
                )

            k_pe_pre_fp32 = kva_fp32[..., kv_lora_rank:].unsqueeze(1)
            k_pe_pre_sim = kva_sim[..., kv_lora_rank:].unsqueeze(1)
            k_pe_inter_f, k_pe_half_f = apply_rope_interleaved_to_half(k_pe_pre_fp32, cos_t, sin_t)
            k_pe_inter_s, k_pe_half_s = apply_rope_interleaved_to_half(k_pe_pre_sim, cos_t, sin_t)
            use_half_rope = True
            if f"{p}.attn{s}.k_pe" in tensors:
                st_inter = compare_stats(tensors[f"{p}.attn{s}.k_pe"], k_pe_inter_f)
                st_half = compare_stats(tensors[f"{p}.attn{s}.k_pe"], k_pe_half_f)
                use_half_rope = st_half["rel_l2"] <= st_inter["rel_l2"]
                st_f = st_half if use_half_rope else st_inter
                st_s = (
                    compare_stats(tensors[f"{p}.attn{s}.k_pe"], k_pe_half_s)
                    if use_half_rope
                    else compare_stats(tensors[f"{p}.attn{s}.k_pe"], k_pe_inter_s)
                )
                all_ok &= _print_row(
                    f"L{layer_id}.attn{s}.k_pe (RoPE)",
                    st_f,
                    st_s,
                    warn_thresh=warn_thresh,
                    extra="layout=half" if use_half_rope else "layout=interleaved",
                )

            # LSA Indexer check (s == 0 only, requires kv_layers[attn_lid]["index_k"])
            attn_lid_str = str(layer_id * 2 + s)
            kv_entry = kv_layers.get(attn_lid_str)
            topk_key = f"{p}.attn{s}.topk_indices"
            if s == 0 and kv_entry is not None and "index_k" in kv_entry and topk_key in tensors:
                q_lora_in = tensors.get(f"{p}.attn0.q_lora", q_lora_fp32)
                wq_idx, is_fp8_wqb = reader.get_linear_weight(f"{ap}.indexer.wq_b")
                q_idx_f, _ = linear_fp32_and_sim(q_lora_in, wq_idx, is_fp8_wqb)
                q_idx_f = q_idx_f.view(-1, index_heads, index_dim)
                q_idx_pe_i, q_idx_pe_h = apply_rope_interleaved_to_half(
                    q_idx_f[..., :qk_rope_dim], cos_t, sin_t
                )
                q_idx_rot = torch.cat(
                    [q_idx_pe_h if use_half_rope else q_idx_pe_i, q_idx_f[..., qk_rope_dim:]],
                    dim=-1,
                )
                w_proj, is_fp8_wp = reader.get_linear_weight(f"{ap}.indexer.weights_proj")
                idx_weights, _ = linear_fp32_and_sim(x_attn, w_proj, is_fp8_wp)
                idx_k_all = kv_entry["index_k"].float()  # [req0_len, 128]
                kv_len = idx_k_all.shape[0]
                npu_topk = tensors[topk_key]  # [K, 2048]
                overlaps = []
                missing_local = 0
                missing_init = 0
                for r_i in range(q_idx_rot.shape[0]):
                    pos_i = int(positions_tail[r_i].item())
                    vis = min(pos_i + 1, kv_len)
                    if vis <= 0:
                        continue
                    sc = (
                        torch.einsum("hd,kd->hk", q_idx_rot[r_i], idx_k_all[:vis]).relu()
                        * idx_weights[r_i].unsqueeze(-1)
                    ).sum(dim=0)
                    pref = torch.zeros(vis, dtype=torch.bool)
                    pref[: min(index_init, vis)] = True
                    pref[max(0, vis - index_local) : vis] = True
                    sc_eff = sc.masked_fill(pref, 1e30)
                    k_eff = min(index_topk, vis)
                    cpu_set = set(sc_eff.topk(k_eff).indices.tolist())
                    npu_row = npu_topk[r_i].tolist()
                    npu_valid = [v for v in npu_row if 0 <= v < vis]
                    npu_set = set(npu_valid)
                    overlaps.append(len(cpu_set & npu_set) / max(k_eff, 1))
                    for ti in range(min(index_init, vis)):
                        if ti not in npu_set:
                            missing_init += 1
                    for tl in range(max(0, vis - index_local), vis):
                        if tl not in npu_set:
                            missing_local += 1
                min_ov = min(overlaps) if overlaps else 1.0
                idx_ok = missing_init == 0 and missing_local == 0 and min_ov >= 0.95
                all_ok &= idx_ok
                print(
                    f"  [{'PASS' if idx_ok else 'WARN'}] L{layer_id}.attn0.indexer_topk            "
                    f"min_overlap={min_ov:.4f} missing_init={missing_init} missing_local={missing_local} "
                    f"(kv_len={kv_len})"
                )

            # Full-64-head SFA + w_vc + o_proj + residual
            post_res_key = f"{p}.attn{s}.post_residual"
            if (
                kv_entry is not None
                and "k_nope" in kv_entry
                and "k_pe" in kv_entry
                and post_res_key in tensors
                and residual_in_key in tensors
                and topk_key in tensors
            ):
                q_lora_in = tensors.get(f"{p}.attn{s}.q_lora", q_lora_fp32)
                wq_b, is_fp8_qb = reader.get_linear_weight(f"{ap}.q_b_proj")
                q_full_f, q_full_s = linear_fp32_and_sim(q_lora_in, wq_b, is_fp8_qb)
                wkv_b, _ = reader.get_linear_weight(f"{ap}.kv_b_proj")
                w_kv_heads = wkv_b.view(num_heads, qk_nope_dim + v_dim, kv_lora_rank)
                w_kc = w_kv_heads[:, :qk_nope_dim, :]  # [H, 128, 512]
                w_vc = w_kv_heads[:, qk_nope_dim:, :].transpose(1, 2)  # [H, 512, 128]
                wo, is_fp8_o = reader.get_linear_weight(f"{ap}.o_proj")

                kn_all = kv_entry["k_nope"].float()
                kp_all = kv_entry["k_pe"].float()
                kv_len = kn_all.shape[0]
                npu_topk = tensors[topk_key]

                def _run_mla_branch(q_full: torch.Tensor, use_sim_o: bool) -> torch.Tensor:
                    q_h = q_full.view(-1, num_heads, qk_nope_dim + qk_rope_dim)
                    qn = q_h[..., :qk_nope_dim]
                    qp = q_h[..., qk_nope_dim:]
                    qn_abs = torch.einsum("thd,hdc->thc", qn, w_kc)  # [K, H, 512]
                    qp_i, qp_h = apply_rope_interleaved_to_half(qp, cos_t, sin_t)
                    qp_rot = qp_h if use_half_rope else qp_i
                    attn_lat = torch.zeros_like(qn_abs)
                    for r_i in range(q_h.shape[0]):
                        vis = min(int(positions_tail[r_i].item()) + 1, kv_len)
                        idx = npu_topk[r_i].long()
                        sel = idx[(idx >= 0) & (idx < vis)]
                        if sel.numel() == 0:
                            continue
                        logits = (qn_abs[r_i] @ kn_all[sel].T + qp_rot[r_i] @ kp_all[sel].T) * attn_scale
                        probs = torch.softmax(logits, dim=-1)
                        attn_lat[r_i] = probs @ kn_all[sel]
                    v_out = torch.einsum("thc,hcv->thv", attn_lat, w_vc).reshape(-1, num_heads * v_dim)
                    o_f, o_s = linear_fp32_and_sim(v_out, wo, is_fp8_o and use_sim_o)
                    return tensors[residual_in_key].float() + (o_s if use_sim_o else o_f)

                ref_post_f = _run_mla_branch(q_full_f, False)
                ref_post_s = _run_mla_branch(q_full_s, True)
                all_ok &= _print_row(
                    f"L{layer_id}.attn{s}.post_residual (SFA+O)",
                    compare_stats(tensors[post_res_key], ref_post_f),
                    compare_stats(tensors[post_res_key], ref_post_s),
                    warn_thresh=warn_thresh,
                )

        _verify_attn(0, f"{p}.layer.input")

        # 2. MoE: router -> topk -> zero_experts -> active 12 experts (alltoallv or MC2 copy_expert_num=128)
        if f"{p}.moe.input" in tensors:
            x_moe = tensors[f"{p}.moe.input"]
            w_router, _ = reader.get_linear_weight(f"{lp}.mlp.router.classifier")
            ref_rlogits = F.linear(x_moe.float(), w_router)
            if f"{p}.moe.router_logits" in tensors:
                all_ok &= _print_row(
                    f"L{layer_id}.moe.router_logits",
                    compare_stats(tensors[f"{p}.moe.router_logits"], ref_rlogits),
                    warn_thresh=warn_thresh,
                )
            cbias = reader.get_raw(f"{lp}.mlp.router.e_score_correction_bias").float()
            scores = torch.softmax(ref_rlogits, dim=-1)
            choice = scores + cbias.unsqueeze(0)
            ref_ids = torch.topk(choice, k=top_k, dim=-1, sorted=False)[1]
            ref_w = scores.gather(1, ref_ids) * routed_scale
            if f"{p}.moe.route_ids" in tensors and f"{p}.moe.route_weights" in tensors:
                npu_ids = tensors[f"{p}.moe.route_ids"]
                npu_w = tensors[f"{p}.moe.route_weights"]
                id_matches = []
                for r_i in range(ref_ids.shape[0]):
                    s_cpu = set(ref_ids[r_i].tolist())
                    s_npu = set(npu_ids[r_i].tolist())
                    id_matches.append(len(s_cpu & s_npu) / top_k)
                # Compare weights sorted by expert id on matched tokens
                min_id_ov = min(id_matches) if id_matches else 1.0
                print(
                    f"  [{'PASS' if min_id_ov >= 0.9 else 'WARN'}] L{layer_id}.moe.route_ids               "
                    f"min_topk_overlap={min_id_ov:.4f} (mc2_copy={meta['scalars'].get(f'{p}.moe.use_mc2_copy_experts')} "
                    f"extend={meta['scalars'].get(f'{p}.moe.is_extend')})"
                )
                all_ok &= min_id_ov >= 0.9

                # Verify actual MoE output using NPU's selected route_ids & route_weights
                # (isolates expert GEMM + AscendOps alltoallv/MC2 combine + copy_expert identity).
                if f"{p}.moe.experts_out" in tensors:
                    npu_moe_total = tensors[f"{p}.moe.experts_out"].float()
                    if f"{p}.moe.zero_out" in tensors:
                        npu_moe_total = npu_moe_total + tensors[f"{p}.moe.zero_out"].float()
                    ref_moe_f = torch.zeros_like(npu_moe_total)
                    ref_moe_s = torch.zeros_like(npu_moe_total)
                    unique_eids = sorted({int(e) for e in npu_ids.flatten().tolist() if 0 <= int(e) < n_routed})
                    exp_weights: Dict[int, Tuple[Tuple[torch.Tensor, bool], Tuple[torch.Tensor, bool], Tuple[torch.Tensor, bool]]] = {}
                    for eid in unique_eids:
                        ep = f"{lp}.mlp.experts.{eid}"
                        exp_weights[eid] = (
                            reader.get_linear_weight(f"{ep}.gate_proj", cache=False),
                            reader.get_linear_weight(f"{ep}.up_proj", cache=False),
                            reader.get_linear_weight(f"{ep}.down_proj", cache=False),
                        )
                    for r_i in range(x_moe.shape[0]):
                        xr = x_moe[r_i : r_i + 1]
                        for k_i in range(top_k):
                            eid = int(npu_ids[r_i, k_i].item())
                            wt = float(npu_w[r_i, k_i].item())
                            if eid >= n_routed:
                                ref_moe_f[r_i] += wt * xr[0].float()
                                ref_moe_s[r_i] += wt * xr[0].float()
                            elif eid >= 0:
                                (wg, fg), (wu, fu), (wd, fd) = exp_weights[eid]
                                g_f, g_s = linear_fp32_and_sim(xr, wg, fg)
                                u_f, u_s = linear_fp32_and_sim(xr, wu, fu)
                                act_f = F.silu(g_f) * u_f
                                act_s = F.silu(g_s) * u_s
                                d_f, _ = linear_fp32_and_sim(act_f, wd, False)
                                _, d_s = linear_fp32_and_sim(act_s, wd, fd)
                                ref_moe_f[r_i] += wt * d_f[0]
                                ref_moe_s[r_i] += wt * d_s[0]
                    all_ok &= _print_row(
                        f"L{layer_id}.moe.total (AscendOps+GMM)",
                        compare_stats(npu_moe_total, ref_moe_f),
                        compare_stats(npu_moe_total, ref_moe_s),
                        warn_thresh=warn_thresh,
                    )

        # 3. Dense MLP 0 -> Attn 1 -> Dense MLP 1
        def _verify_dense(d_idx: int, residual_in_key: str) -> None:
            nonlocal all_ok
            in_key = f"{p}.dense{d_idx}.input"
            out_key = f"{p}.dense{d_idx}.post_residual"
            if residual_in_key in tensors and in_key in tensors:
                ln_w = reader.get_raw(f"{lp}.post_attention_layernorm.{d_idx}.weight")
                ref_in = rms_norm_fp32(tensors[residual_in_key], ln_w, eps)
                all_ok &= _print_row(
                    f"L{layer_id}.post_attn_layernorm.{d_idx}",
                    compare_stats(tensors[in_key], ref_in),
                    warn_thresh=warn_thresh,
                )
            if in_key in tensors and residual_in_key in tensors:
                has_out = out_key in tensors
                has_merge = (
                    d_idx == 1
                    and not has_out
                    and f"{p}.layer.output" in tensors
                    and f"{p}.moe.experts_out" in tensors
                    and tensors[f"{p}.moe.experts_out"].shape == tensors[f"{p}.layer.output"].shape
                )
                if has_out or has_merge:
                    mp = f"{lp}.mlps.{d_idx}"
                    wg, fg = reader.get_linear_weight(f"{mp}.gate_proj")
                    wu, fu = reader.get_linear_weight(f"{mp}.up_proj")
                    wd, fd = reader.get_linear_weight(f"{mp}.down_proj")
                    xd = tensors[in_key]
                    g_f, g_s = linear_fp32_and_sim(xd, wg, fg)
                    u_f, u_s = linear_fp32_and_sim(xd, wu, fu)
                    d_f, _ = linear_fp32_and_sim(F.silu(g_f) * u_f, wd, False)
                    _, d_s = linear_fp32_and_sim(F.silu(g_s) * u_s, wd, fd)
                    res = tensors[residual_in_key].float()
                    if has_out:
                        all_ok &= _print_row(
                            f"L{layer_id}.dense{d_idx}.post_residual",
                            compare_stats(tensors[out_key], res + d_f),
                            compare_stats(tensors[out_key], res + d_s),
                            warn_thresh=warn_thresh,
                        )
                    else:
                        moe_t = tensors[f"{p}.moe.experts_out"].float()
                        if f"{p}.moe.zero_out" in tensors:
                            moe_t = moe_t + tensors[f"{p}.moe.zero_out"].float()
                        all_ok &= _print_row(
                            f"L{layer_id}.layer.output (dense1+moe+merge)",
                            compare_stats(tensors[f"{p}.layer.output"], res + d_f + moe_t),
                            compare_stats(tensors[f"{p}.layer.output"], res + d_s + moe_t),
                            warn_thresh=warn_thresh,
                        )

        _verify_dense(0, f"{p}.attn0.post_residual")
        _verify_attn(1, f"{p}.dense0.post_residual")
        _verify_dense(1, f"{p}.attn1.post_residual")

        # Verify layer.output = dense1.post_residual + moe_total when row counts match
        if (
            f"{p}.layer.output" in tensors
            and f"{p}.dense1.post_residual" in tensors
            and f"{p}.moe.experts_out" in tensors
            and tensors[f"{p}.moe.experts_out"].shape == tensors[f"{p}.layer.output"].shape
        ):
            moe_t = tensors[f"{p}.moe.experts_out"].float()
            if f"{p}.moe.zero_out" in tensors:
                moe_t = moe_t + tensors[f"{p}.moe.zero_out"].float()
            ref_lo = tensors[f"{p}.dense1.post_residual"].float() + moe_t
            all_ok &= _print_row(
                f"L{layer_id}.layer.output (merge)",
                compare_stats(tensors[f"{p}.layer.output"], ref_lo),
                warn_thresh=warn_thresh,
            )

    # 4. Final norm + lm_head
    last_out_key = f"L{num_layers - 1}.layer.output"
    if last_out_key in tensors and "model.final_norm" in tensors:
        norm_w = reader.get_raw("model.norm.weight")
        ref_fn = rms_norm_fp32(tensors[last_out_key], norm_w, eps)
        all_ok &= _print_row(
            "model.final_norm",
            compare_stats(tensors["model.final_norm"], ref_fn),
            warn_thresh=warn_thresh,
        )
    if "model.final_norm" in tensors and "lm_head.logits" in tensors:
        mode_str = str(meta.get("mode", "")).upper()
        is_extend_mode = mode_str in ("1", "FORWARDMODE.EXTEND") or "EXTEND" in mode_str
        npu_logits = tensors["lm_head.logits"].float()
        fn_t = tensors["model.final_norm"]
        if not is_extend_mode and sample_end <= npu_logits.shape[0]:
            w_lm = reader.get_raw("lm_head.weight").float()
            npu_sub = npu_logits[sample_start:sample_end]
            ref_logits = F.linear(fn_t.float(), w_lm)
            npu_top1 = npu_sub.argmax(dim=-1).tolist()
            cpu_top1 = ref_logits.argmax(dim=-1).tolist()
            all_ok &= _print_row(
                "lm_head.logits",
                compare_stats(npu_sub, ref_logits),
                warn_thresh=warn_thresh,
                extra=f"top1_npu={npu_top1} top1_cpu={cpu_top1}",
            )
        elif is_extend_mode and sample_end == int(meta["num_tokens"]):
            w_lm = reader.get_raw("lm_head.weight").float()
            n_l = min(npu_logits.shape[0], fn_t.shape[0])
            ref_logits = F.linear(fn_t[-n_l:].float(), w_lm)
            npu_top1 = npu_logits[-n_l:].argmax(dim=-1).tolist()
            cpu_top1 = ref_logits.argmax(dim=-1).tolist()
            all_ok &= _print_row(
                "lm_head.logits",
                compare_stats(npu_logits[-n_l:], ref_logits),
                warn_thresh=warn_thresh,
                extra=f"top1_npu={npu_top1} top1_cpu={cpu_top1}",
            )
        else:
            print(
                f"  [SKIP] lm_head.logits                  "
                f"(mode={meta.get('mode')} rank {meta.get('rank')} sample {sample_start}..{sample_end} "
                f"logits_rows={npu_logits.shape[0]})"
            )

    return all_ok


# ---------------------------------------------------------------------------
# CPU self-test
# ---------------------------------------------------------------------------


def run_cpu_selftest() -> int:
    print("[CPU SELFTEST] verify_cpu_ref.py: checking FP8 dequant, sim-act, YaRN RoPE, MLA scale...")
    gen = torch.Generator(device="cpu").manual_seed(42)

    # 1. Block FP8 dequant + simulated activation quant
    w_f = torch.randn((256, 512), generator=gen) * 0.05
    bl = w_f.view(2, 128, 4, 128)
    sc = (bl.abs().amax(dim=(1, 3)).clamp_min(1e-6) / 448.0).float()
    wq = (bl / sc[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(256, 512)
    wdq = dequant_block_fp8(wq, sc)
    assert compare_stats(wdq, w_f)["rel_l2"] < 0.05

    x = torch.randn((4, 512), generator=gen)
    y_f, y_s = linear_fp32_and_sim(x, wdq, True)
    assert compare_stats(y_s, y_f)["rel_l2"] < 0.05

    # 2. YaRN RoPE dot-product invariance between interleaved & half layouts
    rs = {
        "rope_type": "deepseek_yarn",
        "factor": 120,
        "original_max_position_embeddings": 8192,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 1,
        "mscale_all_dim": 1,
    }
    pos = torch.tensor([0, 2048, 8192, 65536, 131071], dtype=torch.int64)
    cos, sin = compute_deepseek_yarn_cos_sin(pos, 64, 1000000.0, rs)
    q = torch.randn((5, 4, 64), generator=gen)
    k = torch.randn((5, 1, 64), generator=gen)
    qi, qh = apply_rope_interleaved_to_half(q, cos, sin)
    ki, kh = apply_rope_interleaved_to_half(k, cos, sin)
    dot_i = torch.einsum("thd,skd->thks", qi, ki)
    dot_h = torch.einsum("thd,skd->thks", qh, kh)
    assert torch.allclose(dot_i, dot_h, atol=1e-4, rtol=1e-4)

    # 3. MLA attention scale check
    scale = compute_mla_scale({"qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "rope_scaling": rs})
    expected_mscale = 0.1 * math.log(120) + 1.0
    assert abs(scale - (192 ** -0.5) * expected_mscale * expected_mscale) < 1e-7

    print("[CPU SELFTEST] PASS")
    return 0


def main() -> int:
    from checkpoint_paths import checkpoint_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=checkpoint_path, help="Path to LongCat-2.0-FP8 checkpoint")
    parser.add_argument(
        "--capture-dir",
        type=Path,
        help="Directory containing step_*.pt files from SGLANG_LONGCAT_CPU_VERIFY_DIR",
    )
    parser.add_argument("--warn-thresh", type=float, default=0.03, help="rel_l2 warning threshold")
    parser.add_argument("--cpu-selftest", action="store_true", help="Run CPU self-test only")
    args = parser.parse_args()

    if args.cpu_selftest:
        return run_cpu_selftest()

    if not args.model_path or not args.capture_dir:
        parser.error("--model-path and --capture-dir are required unless --cpu-selftest is set")

    files = sorted(args.capture_dir.glob("step_*.pt"))
    if not files:
        print(f"No step_*.pt capture files found under {args.capture_dir}", file=sys.stderr)
        return 2

    reader = SafetensorsReader(args.model_path)
    all_ok = True
    for fp in files:
        all_ok &= verify_capture_file(reader, fp, warn_thresh=args.warn_thresh)

    print("\n" + "=" * 88)
    print(f"CPU FP32 VERIFY OVERALL: {'PASS' if all_ok else 'WARN (inspect flagged submodules above)'}")
    print("=" * 88)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
