"""Replay the L2 gate's captured BF16 row directly through NPU dynamic block quantization."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import activation_slices as slices
import torch
from gpqa_l2_gate_codes import nearest
from gpqa_l2_gate_native import endpoints
from gpqa_long_prefill import publish
from gpqa_o_proj_reference import BLOCK, activation_reference


def differences(a, b):
    q, s = a
    q0, s0 = b
    changed = (q != q0).nonzero().flatten()
    return {
        "code_bytes": changed.numel(),
        "scale_bits": int((s.view(torch.int32) != s0.view(torch.int32)).sum()),
        "first_code_columns": changed[:16].tolist(),
    }


def execute(x, rows, device, quantize):
    batch = x.to(device).expand(rows, -1).contiguous()
    q, s = quantize(batch)
    if (
        q.dtype != torch.float8_e4m3fn
        or q.shape != batch.shape
        or s.dtype != torch.float32
        or s.shape != (rows, x.numel() // BLOCK)
    ):
        raise ValueError("unexpected isolated quantizer output layout")
    # The original prefill archive recorded the last row.
    return [(q[i].view(torch.uint8).cpu(), s[i].cpu()) for i in sorted({0, rows - 1})]


def probe(row, device, quantize):
    x, raw, scale = row["input"], row["codes"], row["scales"]
    if (
        x.dtype != torch.bfloat16
        or x.shape != (8192,)
        or raw.dtype != torch.uint8
        or raw.shape != x.shape
        or scale.dtype != torch.float32
        or scale.shape != (64,)
        or row["code_dtype"] != "torch.float8_e4m3fn"
    ):
        raise ValueError("unexpected archive layout")
    archive = (raw, scale)
    _, cpu, _ = activation_reference(x)
    cpu_bytes = cpu.flatten().to(torch.float8_e4m3fn).view(torch.uint8)
    columns = (cpu_bytes != raw).nonzero().flatten()
    results = {}
    for rows in (1, 8, 2048):
        first = execute(x, rows, device, quantize)
        second = execute(x, rows, device, quantize)
        if rows == 1:
            single = first[0]
        results[rows] = {
            "last_vs_archive": differences(first[-1], archive),
            "last_vs_single": differences(first[-1], single),
            "first_vs_last": differences(first[0], first[-1]),
            "repeat_last": differences(second[-1], first[-1]),
            "repeat_first": differences(second[0], first[0]),
        }

    peak = x.double().reshape(-1, BLOCK).abs().amax(1, keepdim=True)
    neighbors = []
    for col in columns.tolist():
        b = col // BLOCK
        for side in ("below", "at", "above"):
            z = x.clone()
            if side != "at":
                toward = float("-inf") if side == "below" else float("inf")
                z[col] = torch.nextafter(x[col], torch.full_like(x[col], toward))
            if z[b * BLOCK : (b + 1) * BLOCK].abs().max().item() != peak[b, 0].item():
                raise ValueError(f"neighbor changed block maximum at {col}")
            q, s = single if side == "at" else execute(z, 1, device, quantize)[0]
            v = q[col : col + 1].view(torch.float8_e4m3fn).float().item()
            tie, even, lo, hi = nearest(z[col].reshape(1, 1), peak[b : b + 1], 448)
            is_nearest = v == even.item() or (
                tie.item() and v in (lo.item(), hi.item())
            )
            neighbors.append(
                {
                    "column": col,
                    "side": side,
                    "bf16": z[col].item(),
                    "npu_code": v,
                    "npu_code_byte": q[col].item(),
                    "archive_code_byte_at_original": raw[col].item(),
                    "ideal_midpoint": tie.item(),
                    "ideal_nearest_even": even.item(),
                    "ideal_is_nearest": is_nearest,
                    "scale_changed_vs_single": s[b].item() != single[1][b].item(),
                }
            )
    return {
        "shapes": results,
        "changed_columns": columns.tolist(),
        "neighbors": neighbors,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    args = cli.parse_args()
    import torch_npu
    from sglang.kernels.ops.gemm.npu_block_fp8 import _quantize_input

    device = torch.device("npu:0")
    replay, paths = endpoints(args.run)
    sha = replay["prefix_sha256"]
    prior = slices.read(args.run / "gate_up_fp32_orders.json")
    if prior["prefix_sha256"] != sha or replay["l2_dense1_wide"]["position"] != 2047:
        raise ValueError("wrong source replay")
    report = {
        "prefix_sha256": sha,
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
        "endpoints": {},
    }
    for arm, path in zip(("natural", "decode_order"), paths, strict=True):
        # This run reported one common set of results on all eight ranks.
        row = torch.load(
            path / "L2_gate_gemm_TP0.pt", map_location="cpu", weights_only=True
        )
        if (row["tp"], row["position"], row["input_hash"]) != (0, 2047, sha):
            raise ValueError(f"{arm}: wrong archived operand")
        summary = probe(row, device, _quantize_input)
        expected = next(g for g in prior["endpoints"][arm] if 0 in g["tp"])
        if (
            len(summary["changed_columns"])
            != expected["byte_mismatches"]["x_div_cpu_scale"]
        ):
            raise ValueError(
                f"{arm}: TP0 CPU/archive comparison differs from the prior report"
            )
        report["endpoints"][arm] = summary
        print("SHAPE", arm, json.dumps(summary["shapes"]), flush=True)
        print("NEIGHBORS", arm, json.dumps(summary["neighbors"]), flush=True)
    out = args.run / f"gate_up_single_op_{uuid4().hex[:12]}.json"
    publish(out, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", out)


if __name__ == "__main__":
    main()
