#!/usr/bin/env python3
"""Route 2: Single-card 38-layer streaming LongCat-2.0 FP8 NPU vs CPU FP32 verifier.

Runs a real long prompt (e.g. the exact ~8k-token pre-collapse prefix from GPQA
#71 'generic' or #76 'glu') through ALL 38 layers on a SINGLE Ascend 950DT NPU
by streaming one layer (and MoE experts in small chunks) at a time (< 8 GB HBM).

At every layer (0..37), compares the last ``--tail-tokens`` tokens against exact
CPU FP32 AND CPU simulated 1x128 block-FP8 references across:
  - Over-Embedding (word + 16 OE branches)
  - attn0 (fused_split_qk_norm, q_b, w_kc, YaRN RoPE, LSA indexer topk, SFA, w_vc, o_proj)
  - MoE (router, topk=12, zero_experts_compute_identity_triton, G-B FP8 GMM)
  - dense0, attn1 (shared topk), dense1, layer output, activation absmax/rms
  - final_norm + lm_head top-10 logits

Run ``--cpu-selftest`` on any CPU host with PyTorch to verify helper logic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

# Reuse exact math helpers from verify_cpu_ref.py in the same directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from checkpoint_paths import checkpoint_path  # noqa: E402
from verify_cpu_ref import (  # noqa: E402
    SafetensorsReader,
    apply_rope_interleaved_to_half,
    compare_stats,
    compute_deepseek_yarn_cos_sin,
    compute_mla_scale,
    compute_oe_reference,
    dequant_block_fp8,
    linear_fp32_and_sim,
    rms_norm_fp32,
)


def _npu_linear(
    x: torch.Tensor,
    reader: SafetensorsReader,
    prefix: str,
    device: torch.device,
) -> torch.Tensor:
    from sglang.kernels.ops.gemm.npu_block_fp8 import npu_w8a8_block_fp8_linear

    w = reader.get_raw(f"{prefix}.weight").to(device)
    s_key = f"{prefix}.weight_scale_inv"
    if reader.has(s_key):
        s = reader.get_raw(s_key).to(device)
        return npu_w8a8_block_fp8_linear(x, w, s)
    return F.linear(x.to(w.dtype), w)


def dense0_post_attention_norm(post_attn, reader, layer_prefix):
    """Return the live dense0 input and the exact weight and epsilon used to compute it."""
    import torch_npu

    weight = reader.get_raw(f"{layer_prefix}.post_attention_layernorm.0.weight").to(
        device=post_attn.device, dtype=torch.bfloat16
    )
    eps = float(reader.config.get("rms_norm_eps", 1e-5))
    normalized = torch_npu.npu_rms_norm(post_attn, weight, eps)[0]
    return normalized, weight, eps


def dense_projection(x, reader, projection_prefix, *, int8=False):
    """Apply a streamed dense projection with the selected checkpoint's native path."""
    if int8:
        return reader.dense_linear(x, projection_prefix)
    return _npu_linear(x, reader, projection_prefix, x.device)


def dense_activation_from_gate_up(gate, up, dtype):
    return (F.silu(gate.float()) * up.float()).to(dtype)


def dense_gate_up_activation(x, reader, mlp_prefix, *, int8=False):
    gate = dense_projection(x, reader, f"{mlp_prefix}.gate_proj", int8=int8)
    up = dense_projection(x, reader, f"{mlp_prefix}.up_proj", int8=int8)
    return dense_activation_from_gate_up(gate, up, x.dtype if int8 else torch.bfloat16)


def compare_o_proj_bf16(x, fp8_out, weight_fp32, tail_start, attention_ref, prefix):
    """Replay only this projection. Both NPU paths see the full, original M x K."""
    if x.dtype != torch.bfloat16 or weight_fp32.dtype != torch.float32:
        raise ValueError(f"{prefix}: expected BF16 input and FP32 dequantized weight")
    weight_bf16 = weight_fp32.to(device=x.device, dtype=torch.bfloat16)
    bf16_tail = F.linear(x, weight_bf16)[tail_start:].cpu()
    fp8_tail = fp8_out[tail_start:].cpu()
    x_tail = x[tail_start:].cpu().float()
    isolated_ref, sim_act_ref = linear_fp32_and_sim(x_tail, weight_fp32, True)
    rounded_weight_ref = F.linear(x_tail, weight_bf16.cpu().float())
    values = (bf16_tail, fp8_tail, isolated_ref, sim_act_ref, rounded_weight_ref, attention_ref)
    if any(t.shape != isolated_ref.shape or not torch.isfinite(t).all() for t in values):
        raise ValueError(f"{prefix}: nonfinite value or unexpected output shape")
    return {
        "module": prefix,
        "input_shape": list(x.shape),
        "tail_rows": len(x_tail),
        "bf16_weight_dtype": str(weight_bf16.dtype),
        "fp8_vs_no_act_quant_rel": compare_stats(fp8_tail, isolated_ref)["rel_l2"],
        "bf16_vs_no_act_quant_rel": compare_stats(bf16_tail, isolated_ref)["rel_l2"],
        "sim_act_quant_only_rel": compare_stats(sim_act_ref, isolated_ref)["rel_l2"],
        "fp8_vs_sim_act_quant_rel": compare_stats(fp8_tail, sim_act_ref)["rel_l2"],
        "weight_cast_only_rel": compare_stats(rounded_weight_ref, isolated_ref)["rel_l2"],
        "bf16_vs_rounded_weight_ref_rel": compare_stats(bf16_tail, rounded_weight_ref)["rel_l2"],
        "attention_fp8_vs_fp32_rel": compare_stats(fp8_tail, attention_ref)["rel_l2"],
        "attention_bf16_vs_fp32_rel": compare_stats(bf16_tail, attention_ref)["rel_l2"],
    }


class _RMSHolder:
    def __init__(self, weight: torch.Tensor, eps: float) -> None:
        self.weight = weight
        self.variance_epsilon = eps


def _pad_to_pages(x: torch.Tensor, page_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack [T, 1, D] -> [num_pages, page_size, 1, D] + block_table[1, num_pages]."""
    t = x.shape[0]
    num_pages = math.ceil(t / page_size)
    pad = num_pages * page_size - t
    if pad > 0:
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
    paged = x.reshape(num_pages, page_size, x.shape[1], x.shape[2]).contiguous()
    bt = torch.arange(num_pages, dtype=torch.int32, device=x.device)[None, :]
    return paged, bt


def _extract_reply_and_prompt(rec: Dict[str, Any]) -> Tuple[str, List[Dict[str, str]]]:
    """Extract assistant reply text and user/system prompt messages from EvalScope or plain JSONL."""
    messages = rec.get("messages") or []
    choices = (rec.get("model_output") or {}).get("choices") or []
    assistant_msg = next((m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "assistant"), {})
    reply_msg = (choices[0].get("message") or {}) if choices and isinstance(choices[0], dict) else assistant_msg

    resp = ""
    if isinstance(reply_msg, dict):
        # Prefer whichever field is longer / non-empty (GPQA reasoning runs in reasoning_content or content)
        rc = reply_msg.get("reasoning_content") or ""
        ct = reply_msg.get("content") or ""
        resp = rc if len(rc) >= len(ct) else ct
    if not resp:
        resp = rec.get("model_response") or rec.get("response") or rec.get("prediction") or ""

    prompt_msgs: List[Dict[str, str]] = []
    if isinstance(messages, list) and messages:
        prompt_msgs = [
            {"role": str(m["role"]), "content": str(m.get("content", ""))}
            for m in messages
            if isinstance(m, dict) and m.get("role") != "assistant"
        ]
    elif isinstance(rec.get("input"), str):
        prompt_msgs = [{"role": "user", "content": rec["input"]}]
    elif isinstance(rec.get("prompt"), str):
        prompt_msgs = [{"role": "user", "content": rec["prompt"]}]
    return resp, prompt_msgs


def extract_prompt_tokens(
    model_path: Path,
    pred_jsonl: Optional[Path],
    case_word: str,
    case_index: Optional[int],
    max_tokens: int,
    backoff_words: int,
) -> Tuple[torch.Tensor, str]:
    """Tokenize either a GPQA prediction pre-collapse prefix or a fallback synthetic prompt."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    if pred_jsonl is not None:
        import re

        chosen_text = None
        desc = ""
        target_word_cf = case_word.casefold()
        with pred_jsonl.open(encoding="utf-8") as f:
            for idx, line in enumerate(f, 1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                resp, prompt_msgs = _extract_reply_and_prompt(rec)
                if case_index is not None and idx != case_index:
                    continue
                m = re.search(r"(\b\S+\b)(?:\s+\1){31,}", resp)
                if case_index is None:
                    if not m or m.group(1).casefold() != target_word_cf:
                        continue
                prefix = resp[: m.start()] if m else resp
                words = prefix.split()
                if backoff_words > 0 and len(words) > backoff_words:
                    prefix = " ".join(words[:-backoff_words])
                prompt_text = ""
                if prompt_msgs:
                    try:
                        prompt_text = tok.apply_chat_template(
                            prompt_msgs, tokenize=False, add_generation_prompt=True
                        )
                    except Exception:
                        prompt_text = "\n".join(m["content"] for m in prompt_msgs) + "\n"
                chosen_text = prompt_text + prefix
                desc = f"pred #{idx} word={m.group(1) if m else 'none'} prefix_words={len(prefix.split())}"
                break
        if chosen_text is None:
            raise ValueError(f"Could not locate case_word={case_word!r} / case_index={case_index} in {pred_jsonl}")
        ids = tok.encode(chosen_text, add_special_tokens=False)
        if len(ids) > max_tokens:
            ids = ids[:max_tokens]
        return torch.tensor(ids, dtype=torch.int32), desc

    # Fallback deterministic long prompt if no prediction file supplied
    text = (
        "Analyze the organic synthesis of 1-vinylspiro[3.5]non-5-en-1-ol with KH in THF followed by acid workup. "
        * 300
    )
    ids = tok.encode(text, add_special_tokens=True)[:max_tokens]
    return torch.tensor(ids, dtype=torch.int32), f"synthetic_long_prompt len={len(ids)}"


@torch.no_grad()
def run_streaming_38layer(
    model_path: Path,
    device: torch.device,
    input_ids_cpu: torch.Tensor,
    start_layer: int,
    end_layer: int,
    tail_tokens: int,
    expert_chunk: int,
    report_out: Optional[Path],
    dissect_attn: bool = False,
    compare_bf16_o_proj: bool = False,
    loop_replay=None,
    int8_reader=None,
    record_final_hidden=None,
    record_layer_hidden=None,
    initial_hidden=None,
    record_merge=None,
    record_residual_stage=None,
    resume_after=None,
    attn0_topk=None,
    checkpoint_fp8_layer=None,
) -> int:
    """For a single-layer residual replay, emit (stage, hidden, optional attn0 indices).

    The callback receives live full-sequence device tensors. Resume from a CPU
    residual after attn0 or dense0 with the matching attention indices. Stop
    immediately after the attn1 residual, before either remaining merge term.
    checkpoint_fp8_layer receives the completed FP8 layer number, its full
    output, and the cumulative reference warning flag for this invocation.
    """
    import sgl_kernel_npu  # noqa: F401
    import torch_npu
    from sgl_kernel_npu.moe.zero_experts_compute_identity import (
        zero_experts_compute_identity_triton,
    )
    from sgl_kernel_npu.norm.fused_split_qk_norm import fused_split_qk_norm
    from sglang.kernels.ops.gemm.npu_block_fp8 import npu_w8a8_block_fp8_grouped_matmul
    from sglang.srt.layers.rotary_embedding.rope_variant import (
        DeepseekScalingRotaryEmbedding,
    )

    reader = int8_reader if int8_reader is not None else SafetensorsReader(model_path)
    cfg = reader.config
    num_layers_total = int(cfg.get("num_hidden_layers") or cfg["num_layers"])
    if loop_replay is not None and (
        (end_layer, num_layers_total) != (38, 38) or (start_layer != 0 and initial_hidden is None)
    ):
        raise ValueError("Loop scoring requires a full history through L37 or a restored boundary")
    end_layer = min(end_layer, num_layers_total)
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
    page_size = 128
    rope_theta = float(
        cfg["rope_parameters"]["rope_theta"]
        if "rope_parameters" in cfg and "rope_theta" in cfg["rope_parameters"]
        else cfg["rope_theta"]
    )
    rope_scaling = cfg["rope_scaling"]
    attn_scale = compute_mla_scale(cfg)

    seq_len = int(input_ids_cpu.numel())
    if record_residual_stage is not None:
        if initial_hidden is None or end_layer != start_layer + 1:
            raise ValueError("Residual-stage replay requires one restored layer")
        full_layer_outputs = (loop_replay, record_merge, record_layer_hidden, record_final_hidden, report_out)
        if any(output is not None for output in full_layer_outputs):
            raise ValueError("Residual-stage replay stops before the layer output")
    if resume_after is not None:
        if record_residual_stage is None or resume_after not in ("attn0", "dense0"):
            raise ValueError("A sublayer restore requires a residual probe after attn0 or dense0")
        if (
            attn0_topk is None
            or attn0_topk.device.type != "cpu"
            or attn0_topk.dtype != torch.int32
            or attn0_topk.shape != (seq_len, index_topk)
        ):
            raise ValueError("Expected full CPU int32 attn0 sparse indices at the restored sublayer")
    elif attn0_topk is not None:
        raise ValueError("Provide saved attention indices only with a sublayer restore")
    positions_cpu = torch.arange(seq_len, dtype=torch.int64)
    positions_d = positions_cpu.to(device)
    tail_start = max(0, seq_len - tail_tokens)
    pos_tail_cpu = positions_cpu[tail_start:]

    print(
        f"[STREAM 38L] model={model_path} device={device} seq_len={seq_len} "
        f"layers={start_layer}..{end_layer - 1} tail={tail_start}..{seq_len} expert_chunk={expert_chunk}"
    )

    # 1. Exact Over-Embedding on CPU (fast mmap lookup for seq_len tokens) -> BF16 on NPU
    t0 = time.time()
    if initial_hidden is None:
        hidden_cpu = compute_oe_reference(reader, input_ids_cpu, positions_cpu)
        hidden_d = hidden_cpu.to(device=device, dtype=torch.bfloat16)
        print(f"  [INIT] OE embedding computed in {time.time() - t0:.1f}s | absmax={float(hidden_d.abs().max()):.3f}")
    else:
        if not (0 < start_layer < end_layer) or initial_hidden.shape != (seq_len, hidden_size):
            raise ValueError("Restored boundary must cover the complete sequence and hidden width")
        if initial_hidden.device.type != "cpu" or initial_hidden.dtype != torch.bfloat16:
            raise ValueError("Expected a CPU BF16 residual at the restored boundary")
        hidden_d = initial_hidden.to(device)
        if resume_after:
            print(f"  [RESTORE] L{start_layer:02d} after {resume_after} with attn0 sparse indices", flush=True)
        else:
            print(f"  [RESTORE] L{start_layer - 1:02d} output -> L{start_layer:02d}", flush=True)

    if record_layer_hidden is not None:
        record_layer_hidden(-1 if initial_hidden is None else start_layer - 1, hidden_d)

    # Shared YaRN RoPE on NPU + CPU tail cos/sin
    rope_npu = DeepseekScalingRotaryEmbedding(
        head_size=qk_rope_dim,
        rotary_dim=qk_rope_dim,
        max_position_embeddings=int(rope_scaling["original_max_position_embeddings"]),
        base=rope_theta,
        is_neox_style=False,
        scaling_factor=float(rope_scaling["factor"]),
        dtype=torch.bfloat16,
        beta_fast=int(rope_scaling.get("beta_fast", 32)),
        beta_slow=int(rope_scaling.get("beta_slow", 1)),
        mscale=float(rope_scaling.get("mscale", 1.0)),
        mscale_all_dim=float(rope_scaling.get("mscale_all_dim", 1.0)),
        device=str(device),
    )
    cos_tail, sin_tail = compute_deepseek_yarn_cos_sin(pos_tail_cpu, qk_rope_dim, rope_theta, rope_scaling)

    cu_q_d = torch.tensor([seq_len], dtype=torch.int32, device=device)
    kv_t_d = torch.tensor([seq_len], dtype=torch.int32, device=device)
    lsa_q_d = torch.tensor([0, seq_len], dtype=torch.int64, device=device)
    lsa_k_d = torch.tensor([0, seq_len], dtype=torch.int64, device=device)

    layer_reports: List[Dict[str, Any]] = []
    any_warn = False

    for lid in range(start_layer, end_layer):
        lt0 = time.time()
        lp = f"model.layers.{lid}"
        reader.clear_cache()
        rec: Dict[str, Any] = {"layer": lid}

        def _run_attn(
            s: int,
            x_res_d: torch.Tensor,
            prev_topk_d: Optional[torch.Tensor],
        ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
            ap = f"{lp}.self_attn.{s}"
            ln_w_d = reader.get_raw(f"{lp}.input_layernorm.{s}.weight").to(device=device, dtype=torch.bfloat16)
            x_in_d = torch_npu.npu_rms_norm(x_res_d, ln_w_d, eps)[0]

            # Fuse q_a_proj + kv_a_proj_with_mqa identically to SGLang's fused_qkv_a_proj_with_mqa
            from sglang.kernels.ops.gemm.npu_block_fp8 import npu_w8a8_block_fp8_linear

            w_qa = reader.get_raw(f"{ap}.q_a_proj.weight")
            w_kva = reader.get_raw(f"{ap}.kv_a_proj_with_mqa.weight")
            w_fused = torch.cat([w_qa, w_kva], dim=0).to(device)
            if reader.has(f"{ap}.q_a_proj.weight_scale_inv"):
                s_qa = reader.get_raw(f"{ap}.q_a_proj.weight_scale_inv")
                s_kva = reader.get_raw(f"{ap}.kv_a_proj_with_mqa.weight_scale_inv")
                s_fused = torch.cat([s_qa, s_kva], dim=0).to(device)
                fused_qkv = npu_w8a8_block_fp8_linear(x_in_d, w_fused, s_fused).contiguous()
            else:
                fused_qkv = F.linear(x_in_d.to(w_fused.dtype), w_fused).contiguous()

            q_ln_w = reader.get_raw(f"{ap}.q_a_layernorm.weight").to(device=device, dtype=torch.bfloat16).clone()
            kv_ln_w = reader.get_raw(f"{ap}.kv_a_layernorm.weight").to(device=device, dtype=torch.bfloat16).clone()
            if cfg.get("mla_scale_q_lora", True):
                q_ln_w.mul_((hidden_size / q_lora_rank) ** 0.5)
            if cfg.get("mla_scale_kv_lora", True):
                kv_ln_w.mul_((hidden_size / kv_lora_rank) ** 0.5)

            q_lora_d, k_nope_d, k_pe_d = fused_split_qk_norm(
                fused_qkv,
                _RMSHolder(q_ln_w, eps),
                _RMSHolder(kv_ln_w, eps),
                q_lora_rank,
                kv_lora_rank,
                qk_rope_dim,
                eps=eps,
            )

            q_b_d = _npu_linear(q_lora_d, reader, f"{ap}.q_b_proj", device).view(
                seq_len, num_heads, qk_nope_dim + qk_rope_dim
            )
            q_nope_d, q_pe_d = q_b_d.split([qk_nope_dim, qk_rope_dim], dim=-1)

            wkv_b_f32, _ = reader.get_linear_weight(f"{ap}.kv_b_proj")
            w_kv_bf16 = wkv_b_f32.to(torch.bfloat16).view(num_heads, qk_nope_dim + v_dim, kv_lora_rank)
            w_kc_d = w_kv_bf16[:, :qk_nope_dim, :].to(device).contiguous()
            w_vc_d = w_kv_bf16[:, qk_nope_dim:, :].transpose(1, 2).to(device).contiguous()

            q_nope_abs_d = torch_npu.npu_transpose_batchmatmul(
                q_nope_d.contiguous(),
                w_kc_d,
                perm_x1=(1, 0, 2),
                perm_x2=(0, 1, 2),
                perm_y=(1, 0, 2),
            )
            q_pe_rot_d, k_pe_rot_d = rope_npu.forward_npu(positions_d, q_pe_d.contiguous(), k_pe_d.contiguous())

            # LSA Indexer on s == 0
            idx_overlap = None
            idx_missing_local = 0
            if s == 0:
                wq_idx_d = _npu_linear(q_lora_d, reader, f"{ap}.indexer.wq_b", device).view(
                    seq_len, index_heads, index_dim
                )
                wk_idx_d = _npu_linear(x_in_d, reader, f"{ap}.indexer.wk", device)
                knorm_w_d = reader.get_raw(f"{ap}.indexer.k_norm.weight").to(device=device, dtype=torch.bfloat16)
                k_idx_d = torch_npu.npu_rms_norm(wk_idx_d, knorm_w_d, eps)[0]
                iq_pe, iq_nope = wq_idx_d.split([qk_rope_dim, index_dim - qk_rope_dim], dim=-1)
                ik_pe, ik_nope = k_idx_d.split([qk_rope_dim, index_dim - qk_rope_dim], dim=-1)
                iq_pe, ik_pe = rope_npu.forward_npu(positions_d, iq_pe.contiguous(), ik_pe.unsqueeze(1).contiguous())
                iq_d = torch.cat([iq_pe, iq_nope], dim=-1).contiguous()
                ik_d = torch.cat([ik_pe, ik_nope.unsqueeze(1)], dim=-1).contiguous()
                wp_w_d = reader.get_raw(f"{ap}.indexer.weights_proj.weight").to(device=device, dtype=torch.float32)
                w_idx_d = F.linear(x_in_d.float(), wp_w_d)

                ik_paged, bt_idx = _pad_to_pages(ik_d, page_size)
                topk_d, _ = torch.ops.npu.mlp_lightning_indexer(
                    iq_d,
                    ik_paged,
                    w_idx_d.float(),
                    cur_seq_lengths_query=lsa_q_d,
                    cur_seq_lengths_key=lsa_k_d,
                    block_table=bt_idx,
                    layout_query="TND",
                    layout_key="PA_BSND",
                    sparse_count=index_topk,
                    kv_block_len=1,
                    q_block_len=1,
                    init_num=index_init,
                    local_num=index_local,
                    sparse_mode=3,
                    return_value=False,
                )
                topk_d = topk_d.squeeze(1)

                # CPU indexer reference on tail tokens
                ik_all_cpu = ik_d[:, 0, :].cpu().float()
                iq_tail_cpu = iq_d[tail_start:].cpu().float()
                wi_tail_cpu = w_idx_d[tail_start:].cpu().float()
                topk_tail_cpu = topk_d[tail_start:].cpu()
                ovs = []
                for r_i in range(iq_tail_cpu.shape[0]):
                    vis = int(pos_tail_cpu[r_i].item()) + 1
                    sc = (
                        torch.einsum("hd,kd->hk", iq_tail_cpu[r_i], ik_all_cpu[:vis]).relu()
                        * wi_tail_cpu[r_i].unsqueeze(-1)
                    ).sum(dim=0)
                    pref = torch.zeros(vis, dtype=torch.bool)
                    pref[: min(index_init, vis)] = True
                    pref[max(0, vis - index_local) : vis] = True
                    k_eff = min(index_topk, vis)
                    cpu_set = set(sc.masked_fill(pref, 1e30).topk(k_eff).indices.tolist())
                    npu_set = {v for v in topk_tail_cpu[r_i].tolist() if 0 <= v < vis}
                    ovs.append(len(cpu_set & npu_set) / max(k_eff, 1))
                    for tl in range(max(0, vis - index_local), vis):
                        if tl not in npu_set:
                            idx_missing_local += 1
                idx_overlap = min(ovs) if ovs else 1.0
            else:
                topk_d = prev_topk_d

            # SFA
            kn_paged, bt_kv = _pad_to_pages(k_nope_d, page_size)
            kp_paged, _ = _pad_to_pages(k_pe_rot_d, page_size)
            attn_out_d, _, _ = torch_npu.npu_sparse_flash_attention(
                query=q_nope_abs_d.contiguous(),
                key=kn_paged,
                value=kn_paged,
                query_rope=q_pe_rot_d.contiguous(),
                key_rope=kp_paged,
                sparse_indices=topk_d.unsqueeze(1).contiguous(),
                scale_value=attn_scale,
                actual_seq_lengths_query=cu_q_d,
                actual_seq_lengths_kv=kv_t_d,
                block_table=bt_kv,
                sparse_block_size=1,
                layout_query="TND",
                layout_kv="PA_BSND",
                sparse_mode=3,
                attention_mode=2,
                return_softmax_lse=False,
            )
            v_bmm_d = torch_npu.npu_transpose_batchmatmul(
                attn_out_d.contiguous(),
                w_vc_d,
                perm_x1=(1, 0, 2),
                perm_x2=(0, 1, 2),
                perm_y=(1, 0, 2),
            ).reshape(seq_len, num_heads * v_dim)
            if loop_replay is None:
                o_out_d = _npu_linear(v_bmm_d, reader, f"{ap}.o_proj", device)
            else:
                o_out_d = loop_replay.project(v_bmm_d, reader, f"{ap}.o_proj", _npu_linear)
            post_res_d = x_res_d + o_out_d

            if int8_reader is not None:
                return post_res_d, topk_d, {}

            # CPU FP32 + sim-FP8 check on tail tokens for this attention sublayer
            x_in_tail = x_in_d[tail_start:].cpu()
            wq_a, fq_a = reader.get_linear_weight(f"{ap}.q_a_proj")
            qa_f, qa_s = linear_fp32_and_sim(x_in_tail, wq_a, fq_a)
            q_ln_cpu = reader.get_raw(f"{ap}.q_a_layernorm.weight").float() * (
                (hidden_size / q_lora_rank) ** 0.5 if cfg.get("mla_scale_q_lora", True) else 1.0
            )
            ql_f = rms_norm_fp32(qa_f, q_ln_cpu, eps)
            ql_s = rms_norm_fp32(qa_s, q_ln_cpu, eps)
            wq_b, fq_b = reader.get_linear_weight(f"{ap}.q_b_proj")
            qf_f, _ = linear_fp32_and_sim(ql_f, wq_b, False)
            _, qf_s = linear_fp32_and_sim(ql_s, wq_b, fq_b)
            wo, fo = reader.get_linear_weight(f"{ap}.o_proj")
            kn_cpu = k_nope_d[:, 0, :].cpu().float()
            kp_cpu = k_pe_rot_d[:, 0, :].cpu().float()
            topk_tail = topk_d[tail_start:].cpu()
            w_kc_f = wkv_b_f32.view(num_heads, qk_nope_dim + v_dim, kv_lora_rank)[:, :qk_nope_dim, :]
            w_vc_f = wkv_b_f32.view(num_heads, qk_nope_dim + v_dim, kv_lora_rank)[:, qk_nope_dim:, :].transpose(1, 2)

            def _cpu_sfa_tail(qn_a: torch.Tensor, qp_h: torch.Tensor) -> torch.Tensor:
                lat = torch.zeros_like(qn_a)
                for r_i in range(qn_a.shape[0]):
                    vis = int(pos_tail_cpu[r_i].item()) + 1
                    idx = topk_tail[r_i].long()
                    sel = idx[(idx >= 0) & (idx < vis)]
                    logits = (qn_a[r_i] @ kn_cpu[sel].T + qp_h[r_i] @ kp_cpu[sel].T) * attn_scale
                    lat[r_i] = torch.softmax(logits, dim=-1) @ kn_cpu[sel]
                return lat

            def _cpu_attn_tail(qf_t: torch.Tensor, sim_o: bool, bf16_mid: bool = False) -> torch.Tensor:
                if bf16_mid:
                    qf_t = qf_t.to(torch.bfloat16).float()
                qh = qf_t.view(-1, num_heads, qk_nope_dim + qk_rope_dim)
                wkc_use = w_kc_f.to(torch.bfloat16).float() if bf16_mid else w_kc_f
                wvc_use = w_vc_f.to(torch.bfloat16).float() if bf16_mid else w_vc_f
                qn_a = torch.einsum("thd,hdc->thc", qh[..., :qk_nope_dim], wkc_use)
                _, qp_h = apply_rope_interleaved_to_half(qh[..., qk_nope_dim:], cos_tail, sin_tail)
                if bf16_mid:
                    qn_a = qn_a.to(torch.bfloat16).float()
                    qp_h = qp_h.to(torch.bfloat16).float()
                lat = _cpu_sfa_tail(qn_a, qp_h)
                if bf16_mid:
                    lat = lat.to(torch.bfloat16).float()
                vo = torch.einsum("thc,hcv->thv", lat, wvc_use).reshape(-1, num_heads * v_dim)
                if bf16_mid:
                    vo = vo.to(torch.bfloat16).float()
                of, os_ = linear_fp32_and_sim(vo, wo, fo and sim_o)
                return os_ if sim_o else of

            ref_o_f = _cpu_attn_tail(qf_f, False)
            ref_o_s = _cpu_attn_tail(qf_s, True)
            st_f = compare_stats(o_out_d[tail_start:], ref_o_f)
            st_s = compare_stats(o_out_d[tail_start:], ref_o_s)
            info: Dict[str, Any] = {
                "fp32_rel": st_f["rel_l2"],
                "sim_fp8_rel": st_s["rel_l2"],
                "absmax": st_f["absmax"],
                "idx_overlap": idx_overlap,
                "idx_missing_local": idx_missing_local,
            }
            if compare_bf16_o_proj:
                prefix = f"{ap}.o_proj"
                if not fo:
                    raise ValueError(f"{prefix}: missing block-FP8 checkpoint scales")
                info["o_proj_ab"] = compare_o_proj_bf16(
                    v_bmm_d, o_out_d, wo, tail_start, ref_o_f, prefix
                )
                print("O_PROJ_AB", json.dumps(info["o_proj_ab"], allow_nan=False), flush=True)
            if dissect_attn:
                # Isolated per-stage error (each stage receives NPU's actual input)
                q_lora_npu = q_lora_d[tail_start:].cpu()
                q_b_npu = q_b_d[tail_start:].cpu()
                q_nope_npu = q_nope_d[tail_start:].cpu()
                q_pe_npu = q_pe_d[tail_start:].cpu()
                q_abs_npu = q_nope_abs_d[tail_start:].cpu()
                q_rot_npu = q_pe_rot_d[tail_start:].cpu()
                sfa_npu = attn_out_d[tail_start:].cpu()
                vbmm_npu = v_bmm_d[tail_start:].cpu()
                o_npu = o_out_d[tail_start:].cpu()

                qb_iso_f, qb_iso_s = linear_fp32_and_sim(q_lora_npu, wq_b, fq_b)
                qabs_iso = torch.einsum("thd,hdc->thc", q_nope_npu.float(), w_kc_f)
                _, qrot_iso = apply_rope_interleaved_to_half(q_pe_npu.float(), cos_tail, sin_tail)
                sfa_iso = _cpu_sfa_tail(q_abs_npu.float(), q_rot_npu.float())
                vbmm_iso = torch.einsum("thc,hcv->thv", sfa_npu.float(), w_vc_f).reshape(-1, num_heads * v_dim)
                o_iso_f, o_iso_s = linear_fp32_and_sim(vbmm_npu, wo, fo)

                # Also check end-to-end sim_fp8 with BF16 intermediate casts
                _, qf_s_bf16 = linear_fp32_and_sim(ql_s.to(torch.bfloat16), wq_b, fq_b)
                ref_o_s_bf16 = _cpu_attn_tail(qf_s_bf16, True, bf16_mid=True)
                st_s_bf16 = compare_stats(o_npu, ref_o_s_bf16)

                # Also check kv_a_proj_with_mqa -> k_nope_d isolated
                wkva, fkva = reader.get_linear_weight(f"{ap}.kv_a_proj_with_mqa")
                kva_f, kva_s = linear_fp32_and_sim(x_in_tail, wkva, fkva)
                kv_ln_cpu = reader.get_raw(f"{ap}.kv_a_layernorm.weight").float() * (
                    (hidden_size / kv_lora_rank) ** 0.5 if cfg.get("mla_scale_kv_lora", True) else 1.0
                )
                kl_s = rms_norm_fp32(kva_s[:, :kv_lora_rank], kv_ln_cpu, eps)

                dissect = {
                    "q_lora_fp32": compare_stats(q_lora_npu, ql_f)["rel_l2"],
                    "q_lora_sim": compare_stats(q_lora_npu, ql_s)["rel_l2"],
                    "k_nope_sim": compare_stats(k_nope_d[tail_start:, 0, :].cpu(), kl_s)["rel_l2"],
                    "q_b_fp32": compare_stats(q_b_npu.reshape(-1, num_heads * (qk_nope_dim + qk_rope_dim)), qb_iso_f)["rel_l2"],
                    "q_b_sim": compare_stats(q_b_npu.reshape(-1, num_heads * (qk_nope_dim + qk_rope_dim)), qb_iso_s)["rel_l2"],
                    "w_kc": compare_stats(q_abs_npu, qabs_iso)["rel_l2"],
                    "q_rope": compare_stats(q_rot_npu, qrot_iso)["rel_l2"],
                    "sfa": compare_stats(sfa_npu, sfa_iso)["rel_l2"],
                    "w_vc": compare_stats(vbmm_npu, vbmm_iso)["rel_l2"],
                    "o_proj_fp32": compare_stats(o_npu, o_iso_f)["rel_l2"],
                    "o_proj_sim": compare_stats(o_npu, o_iso_s)["rel_l2"],
                    "e2e_fp32": st_f["rel_l2"],
                    "e2e_sim_fp8": st_s["rel_l2"],
                    "e2e_sim_bf16": st_s_bf16["rel_l2"],
                }
                info["dissect"] = dissect
                print(
                    f"    [DISSECT L{lid:02d}.a{s}] "
                    f"q_lora={dissect['q_lora_sim']:.4f}(f32={dissect['q_lora_fp32']:.4f}) "
                    f"k_nope={dissect['k_nope_sim']:.4f} "
                    f"q_b={dissect['q_b_sim']:.4f}(f32={dissect['q_b_fp32']:.4f}) "
                    f"w_kc={dissect['w_kc']:.4f} rope={dissect['q_rope']:.4f} "
                    f"SFA={dissect['sfa']:.4f} w_vc={dissect['w_vc']:.4f} "
                    f"o_proj={dissect['o_proj_sim']:.4f}(f32={dissect['o_proj_fp32']:.4f}) | "
                    f"e2e: f32={dissect['e2e_fp32']:.4f} sim={dissect['e2e_sim_fp8']:.4f} "
                    f"sim+bf16={dissect['e2e_sim_bf16']:.4f}",
                    flush=True,
                )
            return post_res_d, topk_d, info

        def _run_dense(d_idx: int, x_in_d: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
            mp = f"{lp}.mlps.{d_idx}"
            if int8_reader is not None:
                return int8_reader.dense_mlp(x_in_d, mp), {}
            act_d = dense_gate_up_activation(x_in_d, reader, mp)
            out_d = dense_projection(act_d, reader, f"{mp}.down_proj")
            xt = x_in_d[tail_start:].cpu()
            wg, fg = reader.get_linear_weight(f"{mp}.gate_proj")
            wu, fu = reader.get_linear_weight(f"{mp}.up_proj")
            wd, fd = reader.get_linear_weight(f"{mp}.down_proj")
            gf, gs = linear_fp32_and_sim(xt, wg, fg)
            uf, us = linear_fp32_and_sim(xt, wu, fu)
            df, _ = linear_fp32_and_sim(F.silu(gf) * uf, wd, False)
            _, ds = linear_fp32_and_sim(F.silu(gs) * us, wd, fd)
            sf = compare_stats(out_d[tail_start:], df)
            ss = compare_stats(out_d[tail_start:], ds)
            return out_d, {"fp32_rel": sf["rel_l2"], "sim_fp8_rel": ss["rel_l2"], "absmax": sf["absmax"]}

        def _post_dense0(post_attn0, normalized):
            update, metrics = _run_dense(0, normalized)
            return post_attn0 + update, metrics

        if resume_after is None:
            post_attn0_d, topk0_d, rec["attn0"] = _run_attn(0, hidden_d, None)
            if record_residual_stage is not None:
                record_residual_stage("attn0", post_attn0_d, topk0_d)
        else:
            topk0_d = attn0_topk.to(device)
            if resume_after == "attn0":
                post_attn0_d = hidden_d

        if resume_after != "dense0":
            x_post0_d, _, _ = dense0_post_attention_norm(post_attn0_d, reader, lp)

        if record_residual_stage is not None:
            if resume_after == "dense0":
                post_d0_d = hidden_d
            else:
                post_d0_d, _ = _post_dense0(post_attn0_d, x_post0_d)
                record_residual_stage("dense0", post_d0_d, None)
            post_attn1_d, _, _ = _run_attn(1, post_d0_d, topk0_d)
            record_residual_stage("attn1", post_attn1_d, None)
            return 0

        # MoE is a sibling of the dense0/attn1 residual path.
        router_w_d = reader.get_raw(f"{lp}.mlp.router.classifier.weight").to(device=device, dtype=torch.float32)
        cbias_d = reader.get_raw(f"{lp}.mlp.router.e_score_correction_bias").to(device=device, dtype=torch.float32)
        r_logits_d = F.linear(x_post0_d.float(), router_w_d)
        r_scores_d = torch.softmax(r_logits_d, dim=-1)
        topk_ids_d = torch.topk(r_scores_d + cbias_d.unsqueeze(0), k=top_k, dim=-1, sorted=False)[1].to(torch.int32)
        topk_w_d = (r_scores_d.gather(1, topk_ids_d.long()) * routed_scale).float()

        # Save pre-mask ids/weights for CPU verification
        tail_ids_cpu = topk_ids_d[tail_start:].cpu().clone()
        tail_w_cpu = topk_w_d[tail_start:].cpu().clone()
        tail_x_moe_cpu = x_post0_d[tail_start:].cpu().clone()

        # Run zero_experts_compute_identity_triton (same as LongCat prefill)
        zero_out_d = zero_experts_compute_identity_triton(
            expert_indices=topk_ids_d,
            expert_scales=topk_w_d,
            num_experts=n_routed,
            zero_expert_type="identity",
            hidden_states=x_post0_d,
            identity_mask_value=0,
        )

        # Stream routed experts in chunks using npu_w8a8_block_fp8_grouped_matmul
        moe_out_f32 = zero_out_d.float().clone()
        flat_tok = torch.arange(seq_len, device=device, dtype=torch.int64).unsqueeze(1).expand(-1, top_k).reshape(-1)
        flat_eid = topk_ids_d.reshape(-1)
        flat_wt = topk_w_d.reshape(-1)
        valid_mask = flat_wt > 0
        v_tok = flat_tok[valid_mask]
        v_eid = flat_eid[valid_mask]
        v_wt = flat_wt[valid_mask]

        for c_start in range(0, n_routed, expert_chunk):
            c_end = min(c_start + expert_chunk, n_routed)
            in_chunk = (v_eid >= c_start) & (v_eid < c_end)
            if not bool(in_chunk.any().item()):
                continue
            ce = v_eid[in_chunk] - c_start
            ct = v_tok[in_chunk]
            cw = v_wt[in_chunk]
            order = torch.argsort(ce)
            ce, ct, cw = ce[order], ct[order], cw[order]
            counts = torch.bincount(ce, minlength=c_end - c_start).to(torch.int64)
            active_local = (counts > 0).nonzero(as_tuple=True)[0].tolist()
            gl = counts[active_local].contiguous()
            if int8_reader is not None:
                prefixes = [f"{lp}.mlp.experts.{c_start + i}" for i in active_local]
                g2 = int8_reader.expert_mlp(x_post0_d[ct].contiguous(), prefixes, gl)
                moe_out_f32.index_add_(0, ct, g2.float() * cw.unsqueeze(-1))
                continue
            w13_list, s13_list, w2_list, s2_list = [], [], [], []
            for local_i in active_local:
                eid = c_start + local_i
                ep = f"{lp}.mlp.experts.{eid}"
                wg = reader.get_raw(f"{ep}.gate_proj.weight")
                wu = reader.get_raw(f"{ep}.up_proj.weight")
                sg = reader.get_raw(f"{ep}.gate_proj.weight_scale_inv")
                su = reader.get_raw(f"{ep}.up_proj.weight_scale_inv")
                w13_list.append(torch.cat([wg, wu], dim=0))
                s13_list.append(torch.cat([sg, su], dim=0))
                w2_list.append(reader.get_raw(f"{ep}.down_proj.weight"))
                s2_list.append(reader.get_raw(f"{ep}.down_proj.weight_scale_inv"))
            w13_d = torch.stack(w13_list, dim=0).to(device)
            s13_d = torch.stack(s13_list, dim=0).to(device)
            w2_d = torch.stack(w2_list, dim=0).to(device)
            s2_d = torch.stack(s2_list, dim=0).to(device)

            x_g = x_post0_d[ct].contiguous()
            g13 = npu_w8a8_block_fp8_grouped_matmul(x_g, w13_d, s13_d, gl, 1, torch.bfloat16)
            g_part, u_part = g13.chunk(2, dim=-1)
            act_d = (F.silu(g_part.float()) * u_part.float()).to(torch.bfloat16)
            g2 = npu_w8a8_block_fp8_grouped_matmul(act_d, w2_d, s2_d, gl, 1, torch.bfloat16)
            weighted = g2.float() * cw.unsqueeze(-1)
            moe_out_f32.index_add_(0, ct, weighted)
            del w13_d, s13_d, w2_d, s2_d, g13, act_d, g2
        moe_out_d = moe_out_f32.to(torch.bfloat16)

        if int8_reader is None:
            # CPU FP32 + sim-FP8 MoE check on tail tokens
            ref_moe_f = torch.zeros((tail_x_moe_cpu.shape[0], hidden_size), dtype=torch.float32)
            ref_moe_s = torch.zeros_like(ref_moe_f)
            tail_eids = sorted({int(e) for e in tail_ids_cpu.flatten().tolist() if 0 <= int(e) < n_routed})
            tail_ew = {}
            for eid in tail_eids:
                ep = f"{lp}.mlp.experts.{eid}"
                tail_ew[eid] = (
                    reader.get_linear_weight(f"{ep}.gate_proj", cache=False),
                    reader.get_linear_weight(f"{ep}.up_proj", cache=False),
                    reader.get_linear_weight(f"{ep}.down_proj", cache=False),
                )
            for r_i in range(tail_x_moe_cpu.shape[0]):
                xr = tail_x_moe_cpu[r_i : r_i + 1]
                for k_i in range(top_k):
                    eid = int(tail_ids_cpu[r_i, k_i].item())
                    wt = float(tail_w_cpu[r_i, k_i].item())
                    if eid >= n_routed:
                        ref_moe_f[r_i] += wt * xr[0].float()
                        ref_moe_s[r_i] += wt * xr[0].float()
                    elif eid >= 0:
                        (wg, fg), (wu, fu), (wd, fd) = tail_ew[eid]
                        gf, gs = linear_fp32_and_sim(xr, wg, fg)
                        uf, us = linear_fp32_and_sim(xr, wu, fu)
                        df, _ = linear_fp32_and_sim(F.silu(gf) * uf, wd, False)
                        _, ds = linear_fp32_and_sim(F.silu(gs) * us, wd, fd)
                        ref_moe_f[r_i] += wt * df[0]
                        ref_moe_s[r_i] += wt * ds[0]
            st_mf = compare_stats(moe_out_d[tail_start:], ref_moe_f)
            st_ms = compare_stats(moe_out_d[tail_start:], ref_moe_s)
            rec["moe"] = {"fp32_rel": st_mf["rel_l2"], "sim_fp8_rel": st_ms["rel_l2"], "absmax": st_mf["absmax"]}

        # 3) dense0 -> attn1 -> dense1 + moe_out
        post_d0_d, rec["dense0"] = _post_dense0(post_attn0_d, x_post0_d)
        post_attn1_d, _, rec["attn1"] = _run_attn(1, post_d0_d, topk0_d)
        ln1_post_w = reader.get_raw(f"{lp}.post_attention_layernorm.1.weight").to(device=device, dtype=torch.bfloat16)
        x_post1_d = torch_npu.npu_rms_norm(post_attn1_d, ln1_post_w, eps)[0]
        d1_out_d, rec["dense1"] = _run_dense(1, x_post1_d)
        hidden_d = post_attn1_d + d1_out_d + moe_out_d
        if record_merge is not None:
            record_merge(lid, post_attn1_d, d1_out_d, moe_out_d, hidden_d)
        if record_layer_hidden is not None:
            record_layer_hidden(lid, hidden_d)
        torch.npu.synchronize()

        h_absmax = float(hidden_d.abs().max())
        h_rms = float(hidden_d.float().pow(2).mean().sqrt())
        rec["layer_out_absmax"] = h_absmax
        rec["layer_out_rms"] = h_rms
        rec["elapsed_s"] = round(time.time() - lt0, 2)
        layer_reports.append(rec)

        if int8_reader is not None:
            if not math.isfinite(h_rms):
                raise ValueError(f"L{lid}: non-finite INT8 output")
            print(f"  [INT8] L{lid:02d} out_rms={h_rms:.4f} elapsed_s={rec['elapsed_s']}", flush=True)
            continue

        worst_sim = max(
            rec["attn0"]["sim_fp8_rel"],
            rec["moe"]["sim_fp8_rel"],
            rec["dense0"]["sim_fp8_rel"],
            rec["attn1"]["sim_fp8_rel"],
            rec["dense1"]["sim_fp8_rel"],
        )
        ok_layer = worst_sim < 0.03 and (rec["attn0"]["idx_overlap"] or 1.0) >= 0.95 and rec["attn0"]["idx_missing_local"] == 0
        any_warn |= not ok_layer
        if checkpoint_fp8_layer is not None:
            checkpoint_fp8_layer(lid, hidden_d, any_warn)
        print(
            f"  [{'PASS' if ok_layer else 'WARN'}] L{lid:02d} ({rec['elapsed_s']:5.1f}s) | "
            f"a0={rec['attn0']['sim_fp8_rel']:.4f}(idx={rec['attn0']['idx_overlap']:.3f}) "
            f"moe={rec['moe']['sim_fp8_rel']:.4f} d0={rec['dense0']['sim_fp8_rel']:.4f} "
            f"a1={rec['attn1']['sim_fp8_rel']:.4f} d1={rec['dense1']['sim_fp8_rel']:.4f} | "
            f"out_rms={h_rms:.3f} absmax={h_absmax:.2f}",
            flush=True,
        )

    # Final norm + lm_head on last token (when reaching final layer)
    if end_layer == num_layers_total:
        norm_w_d = reader.get_raw("model.norm.weight").to(device=device, dtype=torch.bfloat16)
        if loop_replay is not None:
            # Row t predicts the token at t+1. Stop before the last target's own row.
            window = hidden_d[loop_replay.start - 1 : loop_replay.stop - 1]
            normed = torch_npu.npu_rms_norm(window, norm_w_d, eps)[0]
            vocab = int(cfg["vocab_size"])
            head = reader.get_raw("lm_head.weight")
            if head.shape[0] < vocab:
                raise ValueError("LM head is smaller than the configured vocabulary")
            logits = F.linear(normed, head[:vocab].to(device=device, dtype=torch.bfloat16))
            loop_replay.record_scores(logits.float().cpu())
            if record_final_hidden is not None:
                record_final_hidden(window.detach().cpu().clone())
            return int(any_warn)
        final_h_d = torch_npu.npu_rms_norm(hidden_d[-1:], norm_w_d, eps)[0]
        lm_w = reader.get_raw("lm_head.weight")
        logits_npu = F.linear(final_h_d, lm_w.to(device=device, dtype=torch.bfloat16)).float().cpu()[0]
        logits_cpu = F.linear(
            rms_norm_fp32(hidden_d[-1:].cpu(), reader.get_raw("model.norm.weight"), eps),
            lm_w.float(),
        )[0]
        top_n = logits_npu.topk(10)
        top_c = logits_cpu.topk(10)
        st_l = compare_stats(logits_npu, logits_cpu)
        print(
            f"\n[FINAL LM_HEAD] rel_l2={st_l['rel_l2']:.6f} cos={st_l['cos']:.6f}\n"
            f"  NPU top10 ids={top_n.indices.tolist()} vals={[round(v, 3) for v in top_n.values.tolist()]}\n"
            f"  CPU top10 ids={top_c.indices.tolist()} vals={[round(v, 3) for v in top_c.values.tolist()]}"
        )

    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report = {"seq_len": seq_len, "layers": layer_reports}
        if compare_bf16_o_proj:
            report["input_ids_sha256_le_i32"] = hashlib.sha256(
                input_ids_cpu.numpy().astype("<i4", copy=False).tobytes()
            ).hexdigest()
        report_out.write_text(json.dumps(report, indent=2))
        print(f"[STREAM 38L] Report saved to {report_out}")

    return 1 if any_warn else 0


def run_cpu_selftest() -> int:
    print("[CPU SELFTEST] verify_38layer_stream.py: checking paging helper & imports...")
    x = torch.randn((300, 1, 64))
    paged, bt = _pad_to_pages(x, 128)
    assert paged.shape == (3, 128, 1, 64)
    assert bt.tolist() == [[0, 1, 2]]
    assert torch.equal(paged.reshape(-1, 1, 64)[:300], x)
    # Exact identity weight leaves only the explicitly injected FP8-arm shift.
    x = torch.ones(3, 128, dtype=torch.bfloat16)
    observed = x.clone()
    observed[0] = 3
    observed[-1] = 2
    ab = compare_o_proj_bf16(x, observed, torch.eye(128), 2, x[-1:].float(), "test.o_proj")
    assert ab["fp8_vs_no_act_quant_rel"] == 1 and ab["bf16_vs_no_act_quant_rel"] == 0
    assert ab["attention_fp8_vs_fp32_rel"] == 1 and ab["attention_bf16_vs_fp32_rel"] == 0
    print("[CPU SELFTEST] PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=checkpoint_path, help="Path to LongCat-2.0-FP8 checkpoint")
    parser.add_argument("--device", type=int, default=0, help="Logical NPU index")
    parser.add_argument("--pred-jsonl", type=Path, default=None, help="GPQA predictions jsonl")
    parser.add_argument("--case-word", type=str, default="generic", help="Repeating word to locate in pred-jsonl")
    parser.add_argument("--case-index", type=int, default=None, help="1-based line index in pred-jsonl")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Max prefix tokens to feed (e.g. 4096 or 8192)")
    parser.add_argument("--backoff-words", type=int, default=32, help="Words to back off before repetition onset")
    parser.add_argument("--start-layer", type=int, default=0)
    parser.add_argument("--end-layer", type=int, default=38)
    parser.add_argument("--tail-tokens", type=int, default=2, help="Number of tail tokens to verify on CPU per layer")
    parser.add_argument("--expert-chunk", type=int, default=64, help="Max experts resident on NPU per GMM chunk")
    parser.add_argument("--report-out", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument("--dissect-attn", action="store_true", help="Print per-stage isolated attention error breakdown")
    parser.add_argument("--compare-bf16-o-proj", action="store_true",
                        help="Replay each FP8 o_proj with BF16 on identical inputs; propagate the original FP8 output")
    parser.add_argument("--cpu-selftest", action="store_true", help="Run CPU self-test only")
    args = parser.parse_args()

    if args.cpu_selftest:
        return run_cpu_selftest()
    if not args.model_path:
        parser.error("--model-path is required unless --cpu-selftest is set")
    if args.compare_bf16_o_proj and (args.start_layer != 0 or args.end_layer <= 0 or args.tail_tokens <= 0):
        parser.error("--compare-bf16-o-proj requires --start-layer 0 and positive --end-layer and --tail-tokens")

    os.environ.setdefault("SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8", "0")
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    ids, desc = extract_prompt_tokens(
        args.model_path, args.pred_jsonl, args.case_word, args.case_index, args.max_tokens, args.backoff_words
    )
    print(f"[PROMPT] {desc} -> {ids.numel()} tokens")
    return run_streaming_38layer(
        model_path=args.model_path,
        device=device,
        input_ids_cpu=ids,
        start_layer=args.start_layer,
        end_layer=args.end_layer,
        tail_tokens=args.tail_tokens,
        expert_chunk=args.expert_chunk,
        report_out=args.report_out,
        dissect_attn=args.dissect_attn,
        compare_bf16_o_proj=args.compare_bf16_o_proj,
    )


if __name__ == "__main__":
    raise SystemExit(main())
