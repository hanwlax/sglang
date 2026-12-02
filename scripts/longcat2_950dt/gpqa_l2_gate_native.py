"""Recompute the captured L2 dense1 gate/up with the actual GEMM operands."""

import argparse
import json
import math
from pathlib import Path

import activation_slices as slices
import torch
from gpqa_l0_dense_wide import operand
from gpqa_long_prefill import publish
from gpqa_o_proj_reference import BLOCK, activation_reference
from gpqa_route_detail import checked, rms
from gpqa_router_upstream import projection


def reconstruct(row):
    x, raw, scale = row["input"], row["codes"], row["scales"]
    w, ws, y = row["weight_codes"], row["weight_scales"], row["output"]
    if (
        row["weight_dtype"] != "torch.float8_e4m3fn"
        or row["code_dtype"] != "torch.float8_e4m3fn"
        or x.dtype != torch.bfloat16
        or y.dtype != torch.bfloat16
        or raw.dtype != torch.uint8
        or w.dtype != torch.uint8
        or scale.dtype != torch.float32
        or ws.dtype != torch.float32
        or x.ndim != 1
        or y.ndim != 1
        or raw.shape != x.shape
        or w.shape != (y.numel(), x.numel())
        or x.numel() % BLOCK
        or y.numel() % BLOCK
        or ws.shape != (y.numel() // BLOCK, x.numel() // BLOCK)
        or scale.shape != (x.numel() // BLOCK,)
    ):
        raise ValueError("unexpected FP8 operands, scales or output layout")
    _, cpu_codes, cpu_scale = activation_reference(checked(x))
    native_codes = checked(raw.view(torch.float8_e4m3fn).reshape(-1, BLOCK))
    native_scale = checked(scale[:, None])
    codes_diff = cpu_codes != native_codes.float()
    scales_diff = cpu_scale != native_scale
    pairs = [
        (cpu_codes, cpu_scale),
        (native_codes, cpu_scale),
        (cpu_codes, native_scale),
        (native_codes, native_scale),
    ]
    inputs = torch.stack([(c.double() * s.double()).flatten() for c, s in pairs])
    outputs = []
    for b, scale_row in enumerate(ws):
        codes = w[b * BLOCK : (b + 1) * BLOCK].view(torch.float8_e4m3fn).double()
        dequant_weight = checked(codes * scale_row.double().repeat_interleave(BLOCK))
        outputs.append(inputs @ dequant_weight.T)
    pred = torch.cat(outputs, dim=1).bfloat16().double()
    return pred, {
        "changed_codes": int(codes_diff.sum()),
        "changed_scales": int(scales_diff.sum()),
        "first_changed_block_column": codes_diff.nonzero()[:12].tolist(),
    }


def summarize(pred, live):
    # pred: two prefill endpoints x four operand choices x output channels
    observed = live[1] - live[0]
    size = rms(observed)
    shifts = pred[1] - pred[0]
    errors = observed - shifts
    rows = {}
    for i, tag in enumerate(("cpu", "native_codes", "native_scales", "native_both")):
        err = pred[:, i] - live
        rows[tag] = {
            "exact_channels": (err == 0).sum(1).tolist(),
            "endpoint_rms": [rms(e) for e in err],
            "endpoint_max_abs": err.abs().amax(1).tolist(),
            "delta_error_rms": rms(errors[i]),
            "delta_error_over_live": rms(errors[i]) / size if size else None,
        }
    return {
        "channels": observed.numel(),
        "live_delta_rms": size,
        **rows,
        "along_cpu_reference_residual": projection(
            {
                "quantized_input_difference": shifts[3] - shifts[0],
                "remaining_after_native_operands": errors[3],
            },
            errors[0],
        ),
    }


def endpoints(run):
    r = slices.read(run / "order_replay.json")
    return r, [Path(r["natural"]), Path(r["arms"]["decode_order"]["path"])]


def analyze(run, baseline):
    current, paths = endpoints(run)
    prior, old_paths = endpoints(baseline)
    sha = current["prefix_sha256"]
    ref = slices.read(baseline / "gate_up_reference.json")
    if any(r["l2_dense1_wide"]["position"] != 2047 for r in (prior, current)) or (
        sha != prior["prefix_sha256"]
        or sha != ref["prefix_sha256"]
        or any(
            slices.read(p / "server.json")["model_path"] != ref["model"]
            for p in paths + old_paths
        )
    ):
        raise ValueError(
            "expected paired position-2047 replays for the same FP8 checkpoint and prefix"
        )

    predicted, observed, agreement, by_tp = [], [], [], {}
    for e, (path, old) in enumerate(zip(paths, old_paths, strict=True)):
        stages = ("dense1.input", "mlps.1.gate_up_proj")
        x, y = [operand(path, stage, 2047, sha) for stage in stages]
        if x.shape != (8, 8192) or y.shape != (8, 3072):
            raise ValueError("unexpected TP8 dense1 layout")
        agreement.append(
            {
                label: torch.equal(value, operand(old, stage, 2047, sha))
                for label, stage, value in zip(
                    ("dense1.input", "gate_up"), stages, (x, y), strict=True
                )
            }
        )
        part = []
        for tp in range(8):
            name = path / f"L2_gate_gemm_TP{tp}.pt"
            if not name.is_file():
                raise ValueError(
                    f"{name}: missing native GEMM capture; restart updated FP8 l0_order launcher"
                )
            r = torch.load(name, map_location="cpu", weights_only=True)
            if (r["tp"], r["position"], r["input_hash"]) != (tp, 2047, sha) or not (
                torch.equal(r["input"].double(), x[tp])
                and torch.equal(r["output"].double(), y[tp])
            ):
                raise ValueError(f"{name}: GEMM row and module witnesses disagree")
            out, diff = reconstruct(r)
            part.append(out)
            by_tp.setdefault(tp, {})[("natural", "decode_order")[e]] = diff
        predicted.append(torch.stack(part))
        observed.append(y)
    # Preserve the per-TP [gate | up] packing before pooling each logical output.
    ys = torch.stack(observed).chunk(2, dim=-1)
    preds = torch.stack(predicted).transpose(1, 2).chunk(2, dim=-1)
    report = {
        "run": str(run),
        "baseline": str(baseline),
        "archive_equal": agreement,
        "operand_differences_by_tp": by_tp,
    }
    print("ARCHIVE_EQUAL", json.dumps(agreement))
    for name, p, y in zip(("gate", "up"), preds, ys, strict=True):
        row = summarize(p.flatten(2), y.flatten(1))
        prior_ratio = ref[name]["delta_error_over_live"]
        row["archived_cpu_delta_error_over_live"] = prior_ratio
        current_ratio = row["cpu"]["delta_error_over_live"]
        row["reproduces_archived_residual"] = (
            all(all(a.values()) for a in agreement)
            and current_ratio is not None
            and prior_ratio is not None
            and math.isclose(current_ratio, prior_ratio, rel_tol=1e-6, abs_tol=1e-10)
        )
        report[name] = row
        print("GATE_NATIVE", name, json.dumps(row, allow_nan=False), flush=True)
    dest = run / "gate_up_native.json"
    publish(dest, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True, help="new native capture run")
    cli.add_argument(
        "--baseline", type=Path, required=True, help="prior gate_up_reference run"
    )
    args = cli.parse_args()
    analyze(args.run, args.baseline)
