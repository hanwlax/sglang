"""Read the L2 routes of an existing native operand cross without sending requests."""

import argparse
import json
from pathlib import Path

import activation_slices as slices
import gpqa_fixed_decode as decode
import torch
from gpqa_long_prefill import digest, publish
from gpqa_o_proj_downstream import routing
from gpqa_route_detail import pre_row

IDS = "L2_moe.route_ids"
WEIGHTS = "L2_moe.route_weights"


def summarize(run):
    cross = slices.read(run / "native_cross.json")
    source = slices.read(Path(cross["source"]) / "o_proj_tp8.json")
    groups = source["groups"]
    natural_path = Path(groups["natural"]["prefill"])
    history = slices.read(natural_path / "request.json")["input_ids"]
    sha = digest(history)
    if (
        len(history) != 4096
        or history[-1] != 444
        or not (sha == source["prefix_sha256"] == cross["prefix_sha256"])
    ):
        raise ValueError("wrong fixed history")
    ranks, info, emitted = decode.verify(Path(cross["decode"]), "fp8", history)
    if any(rank["graph_bs"] != 8 for rank in ranks) or emitted[1] != source["next_id"]:
        raise ValueError("different decode witness")
    dec = ranks[0]["matrices"]

    def read_pair(path):
        if (
            slices.read(path / "request.json")["input_ids"] != history
            or slices.read(path / "server.json")["model_path"] != info["model_path"]
        ):
            raise ValueError(f"different prefix or checkpoint: {path}")
        return {
            key: pre_row(path, key, len(history) - 1, sha) for key in (IDS, WEIGHTS)
        }

    natural = read_pair(natural_path)
    controls = {
        "prefill": natural,
        "both_decode": read_pair(Path(groups["all8"]["prefill"])),
    }
    target = sorted(set(natural[IDS].tolist()) ^ set(dec[IDS].tolist()))
    results = {}
    for name in ("prefill", "both_decode", "decode_codes", "decode_scales"):
        arm = cross["arms"][name]
        observed = read_pair(Path(arm["path"]))
        if name in controls:
            witness = arm["control_equal"]
            if not (
                witness["all_local_outputs"]
                and witness["L4_scores"]
                and witness["top12_by_layer"] == [True] * 8
            ):
                raise ValueError(f"{name}: native cross endpoint control failed")
            for key in (IDS, WEIGHTS):
                # topk(sorted=False) can return the same weighted set in another order.
                ref = controls[name]
                if not torch.equal(
                    observed[key][observed[IDS].argsort()], ref[key][ref[IDS].argsort()]
                ):
                    raise ValueError(
                        f"{name}: independent L2 control differs for {key}"
                    )
        route = routing(lambda key, row=observed: (natural[key], row[key], dec[key]), 2)
        matches = not (
            route["decode_only_vs_matched"] or route["matched_only_vs_decode"]
        )
        weights = dict(
            zip(observed[IDS].tolist(), observed[WEIGHTS].tolist(), strict=True)
        )
        results[name] = {
            "matches_decode_top12": matches,
            "removed_vs_natural": route["natural_to_matched_removed"],
            "added_vs_natural": route["natural_to_matched_added"],
            "selected_weights": {i: weights.get(i) for i in target},
            "weight_gap": route["route_weight_distances"],
        }
    return {
        "prefix_sha256": sha,
        "position": len(history) - 1,
        "decode": cross["decode"],
        "arms": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    run = parser.parse_args().run
    report = summarize(run)
    for name, arm in report["arms"].items():
        print("L2_CROSS", name, json.dumps(arm, allow_nan=False))
    dest = run / "native_cross_l2.json"
    publish(dest, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", dest)


if __name__ == "__main__":
    main()
