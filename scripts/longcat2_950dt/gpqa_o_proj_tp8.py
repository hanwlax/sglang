"""Match the L0 attn1 O projection inputs on TP6, its complement, and all of TP8."""

import argparse
import json
import uuid
from pathlib import Path

import activation_slices as slices
import gpqa_fixed_decode as decode
import torch
from gpqa_long_prefill import digest, fixed, publish
from gpqa_o_proj_downstream import compare_layers
from gpqa_route_detail import rms

GROUPS = {
    "natural": (),
    "tp6": (6,),
    "other7": (0, 1, 2, 3, 4, 5, 7),
    "all8": tuple(range(8)),
}


def check_rows(records, reference, baseline, selected, sha):
    gaps = []
    for tp, (r, d, p) in enumerate(zip(records, reference, baseline, strict=True)):
        if (r["tp"], d["tp"], r["pid"], r["input_hash"]) != (tp, tp, d["pid"], sha):
            raise ValueError(f"TP{tp}: wrong worker or token")
        if (
            r["input_shape"] != [4096, 1024]
            or r["output_shape"] != [4096, 8192]
            or d["input_shape"] != [8, 1024]
            or d["output_shape"] != [8, 8192]
            or r["method"] != d["method"]
            or r["weight_dtype"] != d["weight_dtype"]
        ):
            raise ValueError(f"TP{tp}: wrong operator or layout")
        if not torch.equal(r["original"], p["original"]) or not torch.equal(
            r["input"], d["input"] if tp in selected else p["original"]
        ):
            raise ValueError(f"TP{tp}: input intervention or repeat witness failed")
        if tp not in selected and not torch.equal(r["output"], p["output"]):
            raise ValueError(f"TP{tp}: untouched local output changed")
        gaps.append(rms(r["output"].double() - d["output"].double()))
    return gaps


def capture_input_groups(args, groups):
    ids = fixed(args.work)
    if (len(ids), ids[-1]) != (4096, 444):
        raise ValueError("expected the fixed 4096-token generic history")
    args.tp, args.label, args.tokens, args.ids = (
        8,
        "fp8",
        len(ids),
        args.work / "prefix.json",
    )
    sha = digest(ids)
    run = args.work / ("o_proj_tp8_" + uuid.uuid4().hex[:12])
    run.mkdir()
    print("RUN", run, flush=True)
    decode.capture(args, ids, run, lengths=(len(ids),))
    dec = Path((run / "fp8-4096.path").read_text().strip())
    ranks, info, emitted = decode.verify(dec, "fp8", ids)
    if ranks[0]["graph_bs"] != 8 or any("attn1_o_proj" not in rank for rank in ranks):
        raise ValueError(
            "restart the probe launcher with LONGCAT_CAPTURE_DENSE1_MATCH=o_proj_tp8"
        )
    reference = [rank["attn1_o_proj"] for rank in ranks]
    report = {
        "decode": str(dec),
        "prefix_sha256": sha,
        "next_id": emitted[1],
        "groups": {},
    }
    for name in groups:
        selected = GROUPS[name]
        spec = {
            "stage": "o_proj_tp8",
            "prefix_sha256": sha,
            "inputs_by_tp": {i: reference[i]["input"] for i in selected},
        }
        path = slices.capture(args, dense1_match=spec)
        publish(run / f"{name}.path", str(path) + "\n")
        if slices.read(path / "server.json")["model_path"] != info["model_path"]:
            raise ValueError("different prefill checkpoint")
        rows = [
            torch.load(
                path / f"attn1_o_proj_TP{i}.pt", weights_only=True, map_location="cpu"
            )
            for i in range(8)
        ]
        if name == "natural":
            baseline, natural = rows, path
        gaps = check_rows(rows, reference, baseline, selected, sha)
        print("LOCAL_GAP", name, gaps, flush=True)
        group = {
            "prefill": str(path),
            "selected": selected,
            "full_local_gap_rms_by_tp": gaps,
        }
        if name != "natural":
            group["layers"] = compare_layers(
                natural, path, ranks[0]["matrices"], len(ids) - 1, sha
            )
            for layer in group["layers"]:
                if layer["layer"] in (2, 3, 4):
                    print("ROUTE", name, json.dumps(layer, allow_nan=False), flush=True)
        report["groups"][name] = group
    out = run / "o_proj_tp8.json"
    publish(out, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", out)
    return run


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--url", default="http://127.0.0.1:10086")
    cli.add_argument("--timeout", default=3600, type=int)
    args = cli.parse_args()
    capture_input_groups(args, GROUPS)


if __name__ == "__main__":
    main()
