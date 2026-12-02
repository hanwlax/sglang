"""Compare downstream responses to archived INT8 and FP8 L0 order interventions."""

import argparse
import json
from pathlib import Path

import activation_slices as slices
from gpqa_block_updates import RESIDUALS, split_update
from gpqa_dense1_trace import hidden
from gpqa_long_prefill import digest
from gpqa_route_detail import pre_row, rms


def summarize(report, label):
    p = Path(report["natural"])
    arm = report["arms"]["decode_order"]
    m = Path(arm["path"])
    ids = slices.read(p / "request.json")["input_ids"]
    sha = digest(ids)
    if (
        sha != report["prefix_sha256"]
        or slices.read(m / "request.json")["input_ids"] != ids
        or not Path(report["decode"]).name.startswith(f"lcdecode-{label}-")
    ):
        raise ValueError(f"{label}: inconsistent replay identity")
    widths = arm["full_width"]
    residual = widths["L0_moe.input.residual"]
    seed = residual["intervention_rms"]
    if (
        seed <= 0
        or residual["matched_gap_rms"] != 0
        or any(
            report[k] != 0
            for k in ("partial_gap_rms", "incoming_gap_rms", "decode_tree_error_rms")
        )
    ):
        raise ValueError(f"{label}: L0 intervention did not isolate the residual")
    for layer in range(8):
        key = f"L{layer}_layer.output"
        out = widths[key]
        route = arm["routes"][str(layer)]
        print(
            "LAYER",
            label,
            layer,
            json.dumps(
                {
                    "output_shift_over_L0_residual_shift": out["intervention_rms"]
                    / seed,
                    "remaining_output_gap_ratio": out["remaining_ratio"],
                    "removed": route["natural_to_matched_removed"],
                    "added": route["natural_to_matched_added"],
                    "remaining_weight_gap_ratio": route["route_weight_distances"][
                        "remaining_ratio"
                    ],
                }
            ),
        )
        if layer not in (1, 2, 7):
            continue
        stages = ("layer.input", "layer.output", "moe.branch_with_identity", *RESIDUALS)
        before, after = (
            {
                k: hidden(pre_row(path, f"L{layer}_{k}", len(ids) - 1, sha))
                for k in stages
            }
            for path in (p, m)
        )
        terms = split_update(before, after)
        print(
            "SAMPLED",
            label,
            layer,
            json.dumps(
                {
                    "channels": 30,
                    "incoming_shift_rms": rms(
                        after["layer.input"] - before["layer.input"]
                    ),
                    "terms_along_update_shift": {
                        k: {"shift_rms": t["delta_rms"], "projection": t["projection"]}
                        for k, t in terms.items()
                    },
                }
            ),
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for label in ("int8", "fp8"):
        cli.add_argument(
            f"--{label}", type=Path, required=True, help="replay run directory"
        )
    args = cli.parse_args()
    reports = {
        k: slices.read(path / "order_replay.json") for k, path in vars(args).items()
    }
    if any(reports["int8"][k] != reports["fp8"][k] for k in ("prefix_sha256", "tree")):
        raise ValueError("expected identical token history and intervention tree")
    for label, report in reports.items():
        summarize(report, label)


if __name__ == "__main__":
    main()
