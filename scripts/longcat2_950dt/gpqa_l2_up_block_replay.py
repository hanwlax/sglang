"""Replay L2 dense1 up[641] on TP0 of the archived decode_order prefill."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

import activation_slices as slices
import torch
from gpqa_l2_gate_native import endpoints
from gpqa_l2_up_boundary import block_dots, boundary, exact_terms
from gpqa_long_prefill import publish
from gpqa_o_proj_reference import BLOCK

M, N, K = 2048, 3072, 8192
UP = 641
PACKED = N // 2 + UP
BLOCKS = K // BLOCK
FP8 = torch.float8_e4m3fn


def load_target(run):
    replay, (_, path) = endpoints(run)
    prior = slices.read(run / "gate_up_native_up_boundary.json")
    sha = replay["prefix_sha256"]
    if prior["prefix_sha256"] != sha or prior["position"] != M - 1:
        raise ValueError("previous boundary report is from a different endpoint")
    (target,) = [
        r
        for r in prior["endpoints"]["decode_order"]
        if r["tp"] == 0 and r["local_up"] == UP
    ]
    file = path / "L2_gate_gemm_TP0.pt"
    row = torch.load(file, weights_only=True, map_location="cpu")
    if (row["position"], row["tp"], row["input_hash"]) != (M - 1, 0, sha):
        raise ValueError(f"unexpected capture identity in {file}")
    layouts = {
        "codes": ((K,), torch.uint8),
        "weight_codes": ((N, K), torch.uint8),
        "scales": ((BLOCKS,), torch.float32),
        "weight_scales": ((N // BLOCK, BLOCKS), torch.float32),
        "output": ((N,), torch.bfloat16),
    }
    for name, (shape, dtype) in layouts.items():
        t = row[name]
        if t.shape != shape or t.dtype != dtype:
            raise ValueError(f"unexpected {name} layout")
    if (row["code_dtype"], row["weight_dtype"]) != (str(FP8), str(FP8)):
        raise ValueError("expected FP8 E4M3FN operands")
    if not torch.isfinite(row["output"]).all():
        raise ValueError("nonfinite archived output")
    terms = exact_terms(
        block_dots(row, PACKED), row["scales"], row["weight_scales"][PACKED // BLOCK]
    )
    if (
        sum(terms) != Fraction(target["exact_sum_fraction"])
        or target["live_bf16"] != row["output"][PACKED].item()
        or target["bf16_steps_to_live"] != 1
    ):
        raise ValueError("archived operands do not reproduce the previous target")
    return row, terms, str(file), sha


def make_replay(row, device, matmul):
    # Only the last input row was saved. Fill the other rows with copies and
    # change only the last row between calls. Keep all original scales fixed.
    raw = row["codes"].to(device)
    batch = raw.expand(M, K).contiguous()
    x = batch.view(FP8)
    sx = row["scales"].to(device).expand(M, BLOCKS).contiguous()
    w = row["weight_codes"].to(device).view(FP8).t()
    sw = row["weight_scales"].to(device).t()

    def evaluate(start, stop):
        batch[-1].zero_()
        if start < stop:
            cols = slice(start * BLOCK, stop * BLOCK)
            batch[-1, cols].copy_(raw[cols])
        y = matmul(
            x,
            w,
            scale=sw,
            pertoken_scale=sx,
            output_dtype=torch.bfloat16,
            group_sizes=[1, BLOCK, BLOCK],
        )
        if y.shape != (M, N) or y.dtype != torch.bfloat16:
            raise ValueError("unexpected npu_quant_matmul output")
        return y[-1].cpu().clone()

    return evaluate


def scan(evaluate, terms, archived):
    full = evaluate(0, BLOCKS)
    changed = full.view(torch.int16) != archived.view(torch.int16)
    report = {
        "full": {
            "target_matches_archive": not changed[PACKED].item(),
            "row_bytewise_mismatched_channels": int(changed.sum()),
            **boundary(sum(terms), full[PACKED]),
        }
    }
    print("FULL", json.dumps(report["full"]), flush=True)
    if not report["full"]["target_matches_archive"]:
        return {**report, "status": "full_target_mismatch"}
    zero = evaluate(0, 0)
    if not (zero == 0).all():
        return {
            **report,
            "status": "zero_control_failed",
            "zero_nonzero_channels": int((zero != 0).sum()),
        }

    singles, prefixes = [], []
    for b in range(BLOCKS):
        live = evaluate(b, b + 1)[PACKED]
        singles.append({"block": b, **boundary(terms[b], live)})
    for count in range(1, BLOCKS + 1):
        live = evaluate(0, count)[PACKED]
        prefixes.append({"blocks": count, **boundary(sum(terms[:count]), live)})
    report.update(single=singles, prefix=prefixes)
    bad_single = [s["block"] for s in singles if s["bf16_steps_to_live"]]
    bad_prefix = [p["blocks"] for p in prefixes if p["bf16_steps_to_live"]]
    repeat_ok = (
        prefixes[-1]["live_bf16"] == full[PACKED].item()
        and prefixes[0]["live_bf16"] == singles[0]["live_bf16"]
    )
    report["summary"] = {
        "single_mismatch_blocks": bad_single,
        "prefix_mismatch_counts": bad_prefix,
        "first_mismatch_prefix_length": next(iter(bad_prefix), None),
        "repeat_controls_match": repeat_ok,
    }
    report["status"] = "ok" if repeat_ok else "repeat_control_failed"
    print("BLOCK_SUMMARY", json.dumps(report["summary"]), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    row, terms, file, sha = load_target(args.run)
    import torch_npu

    with torch.inference_mode():
        evaluate = make_replay(row, "npu:0", torch.ops.npu.npu_quant_matmul)
        report = scan(evaluate, terms, row["output"])
    report.update(
        arm="decode_order",
        tp=0,
        local_up=UP,
        packed_channel=PACKED,
        input_shape=[M, K],
        weight_shape=[N, K],
        block_size=BLOCK,
        prefix_sha256=sha,
        capture=file,
        torch=str(torch.__version__),
        torch_npu=str(torch_npu.__version__),
    )
    out = args.run / f"up641_block_replay_{uuid4().hex[:12]}.json"
    publish(out, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", out, flush=True)
    if report["status"] != "ok":
        raise SystemExit(report["status"])


if __name__ == "__main__":
    main()
