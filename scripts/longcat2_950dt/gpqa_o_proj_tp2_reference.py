"""Check whether normalization arithmetic explains the TP2 prefill reference error."""

import argparse
import json
from pathlib import Path

import activation_slices as slices
import gpqa_fixed_decode as decode
import torch
from gpqa_long_prefill import digest, fixed, publish
from gpqa_o_proj_reference import BLOCK, activation_reference, weight_shard
from gpqa_route_detail import checked, rms


def compare(w, row, archived, expected):
    x, y = row["input"], row["output"]
    base, codes, scale = activation_reference(checked(x))
    blocks = x.float().reshape(-1, BLOCK)
    peak = blocks.abs().amax(1, keepdim=True)
    denom = torch.where(peak == 0, 1.0, peak)
    safe_scale = torch.where(peak == 0, 1.0, scale)
    # Keep the dequantization scale identical. Only change the arithmetic before
    # E4M3 rounding. For BF16 input the FP64 quotient also resolves FP32 tie drift.
    candidates = {
        "divide_by_scale_fp32": blocks / safe_scale,
        "multiply_inverse_scale_fp32": blocks * safe_scale.reciprocal(),
        "multiply_448_over_amax_fp32": blocks * (448.0 / denom),
        "multiply_then_divide_fp32": (blocks * 448.0) / denom,
        "divide_then_multiply_fp32": (blocks / denom) * 448.0,
        "normalized_fp64": (blocks.double() * 448.0) / denom.double(),
    }
    # Bracket exact midpoints with adjacent FP32 values to test both rounding
    # directions. Identify ties using BF16 operands in FP64 before division.
    levels = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).double()
    midpoints = (levels[:-1] + levels[1:]) * 0.5
    scaled = candidates["normalized_fp64"].abs()
    nearest = midpoints[
        torch.searchsorted(midpoints, scaled).clamp_max(len(midpoints) - 1)
    ]
    ties = (peak != 0) & (blocks.abs().double() * 448 == nearest * peak.double())
    normalized = candidates["normalized_fp64"].float()
    for name, toward in (
        ("midpoint_to_zero", torch.zeros_like(normalized)),
        ("midpoint_away", normalized.sign() * float("inf")),
    ):
        candidates[name] = torch.where(
            ties, torch.nextafter(normalized, toward), normalized
        )
    result = {}
    for name, normalized in candidates.items():
        q = normalized.clamp(-448, 448).to(torch.float8_e4m3fn).float()
        dequantized = (q.double() * scale.double()).flatten()
        prediction = checked((w @ dequantized).to(y.dtype))
        if name == "divide_by_scale_fp32" and (
            not torch.equal(dequantized, base) or not torch.equal(prediction, archived)
        ):
            raise ValueError("CPU baseline differs from the previously injected output")
        error = prediction.double() - y.double()
        stats = {
            "error_rms": rms(error),
            "max_abs": error.abs().max().item(),
            "exact_channels": int((error == 0).sum()),
        }
        if name == "divide_by_scale_fp32" and stats != expected:
            raise ValueError("endpoint residual differs from the scale-routes report")
        stats["exact_midpoints"] = int(ties.sum())
        changed = (q != codes).nonzero().tolist()
        stats["code_changes"] = [
            {
                "block": b,
                "col_in_block": c,
                "input": blocks[b, c].item(),
                "amax": peak[b].item(),
                "base_code_value": codes[b, c].item(),
                "candidate_code_value": q[b, c].item(),
                "exact_midpoint": bool(
                    896.0 * blocks[b, c].double()
                    == (q[b, c].double() + codes[b, c].double()) * peak[b].double()
                ),
            }
            for b, c in changed
        ]
        result[name] = stats
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--run", type=Path, required=True, help="completed o_proj_scale_routes run"
    )
    run = cli.parse_args().run
    split = slices.read(run / "o_proj_scale_routes.json")
    source = Path(split["source_run"])
    match = slices.read(source / "o_proj_tp8.json")
    ids = fixed(source.parent)
    ranks, info, emitted = decode.verify(Path(match["decode"]), "fp8", ids)
    sha = digest(ids)
    if (len(ids), ids[-1], emitted[1], ranks[2]["graph_bs"]) != (
        4096,
        444,
        126640,
        8,
    ) or (sha != match["prefix_sha256"] or sha != split["prefix_sha256"]):
        raise ValueError("different target or history")
    natural = Path(match["groups"]["natural"]["prefill"])

    def record(path):
        if (
            slices.read(path / "request.json")["input_ids"] != ids
            or slices.read(path / "server.json")["model_path"] != info["model_path"]
        ):
            raise ValueError("different prefill history or checkpoint")
        row = torch.load(
            path / "attn1_o_proj_TP2.pt", map_location="cpu", weights_only=True
        )
        if (row["input_hash"], row["tp"]) != (sha, 2):
            raise ValueError("different TP or history in projection record")
        return row

    p, d = record(natural), ranks[2]["attn1_o_proj"]
    if d["tp"] != 2 or d["pid"] != p["pid"]:
        raise ValueError("wrong archived projection worker")
    w = weight_shard(Path(info["model_path"]), 2)
    results = {}
    for arm, row in (("pp", p), ("dd", d)):
        injected = record(Path(split["arms"][arm]["prefill"]))
        if not torch.equal(injected["original_output"], p["output"]) or not torch.equal(
            injected["input"], p["input"]
        ):
            raise ValueError("natural prefill repeat witness changed")
        results[arm] = compare(
            w, row, injected["output"], split["reference_by_tp"][2][arm]
        )
        for name, stats in results[arm].items():
            print(
                "TP2",
                arm,
                name,
                "exact",
                stats["exact_channels"],
                "rms",
                stats["error_rms"],
                "changed_codes",
                len(stats["code_changes"]),
                flush=True,
            )
    dest = run / "tp2_reference.json"
    publish(
        dest,
        json.dumps(
            {"prefix_sha256": sha, "tp": 2, "endpoints": results},
            indent=2,
            allow_nan=False,
        )
        + "\n",
    )
    print("REPORT", dest)


if __name__ == "__main__":
    main()
