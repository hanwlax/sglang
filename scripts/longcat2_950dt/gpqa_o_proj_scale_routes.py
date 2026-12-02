"""Replay crossed activation rows and block scales at the eight L0 attn1 O outputs."""

import argparse
import json
import uuid
from pathlib import Path

import activation_slices as slices
import gpqa_fixed_decode as decode
import torch
from gpqa_long_prefill import digest, fixed, publish
from gpqa_o_proj_downstream import compare_layers
from gpqa_o_proj_reference import activation_reference, weight_shard
from gpqa_o_proj_tp8 import check_rows
from gpqa_route_detail import checked, pre_row, rms

# Each pair selects the source of the activation and the source of its block scales.
ARMS = {"pp": (0, 0), "dd": (1, 1), "pd": (0, 1), "dp": (1, 0)}


def rows(path):
    return [
        torch.load(
            path / f"attn1_o_proj_TP{i}.pt", map_location="cpu", weights_only=True
        )
        for i in range(8)
    ]


def replay(weight, p, d):
    inputs = [checked(r["input"]) for r in (p, d)]
    scales = [activation_reference(x)[2] for x in inputs]
    outputs = {}
    for arm, (i, j) in ARMS.items():
        qx = activation_reference(inputs[i], scales[j])[0]
        outputs[arm] = checked((weight @ qx).to(p["output"].dtype))
    errors = {}
    for arm, row in (("pp", p), ("dd", d)):
        delta = outputs[arm].double() - row["output"].double()
        errors[arm] = {
            "error_rms": rms(delta),
            "max_abs": delta.abs().max().item(),
            "exact_channels": int((delta == 0).sum()),
        }
    return outputs, errors


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True, help="completed o_proj_tp8 run")
    cli.add_argument("--url", default="http://127.0.0.1:10086")
    cli.add_argument("--timeout", type=int, default=3600)
    a = cli.parse_args()
    archive = slices.read(a.run / "o_proj_tp8.json")
    work = a.run.parent
    ids = fixed(work)
    sha = digest(ids)
    pos = len(ids) - 1
    natural = Path(archive["groups"]["natural"]["prefill"])
    all8 = Path(archive["groups"]["all8"]["prefill"])
    ranks, info, emitted = decode.verify(Path(archive["decode"]), "fp8", ids)
    if (pos, ids[-1], ranks[0]["graph_bs"], emitted[1]) != (
        4095,
        444,
        8,
        126640,
    ) or sha != archive["prefix_sha256"]:
        raise ValueError("wrong fixed decode endpoint")
    model = info["model_path"]
    for path in (natural, all8):
        if (
            slices.read(path / "request.json")["input_ids"] != ids
            or slices.read(path / "server.json")["model_path"] != model
        ):
            raise ValueError(f"wrong archived prefill at {path}")
    baseline = rows(natural)
    decoded = [rank["attn1_o_proj"] for rank in ranks]
    check_rows(baseline, decoded, baseline, (), sha)
    if any(check_rows(rows(all8), decoded, baseline, range(8), sha)):
        raise ValueError("archived all8 endpoint differs from decode locally")
    out = work / ("o_proj_scale_routes_" + uuid.uuid4().hex[:12])
    out.mkdir()
    print("RUN", out, flush=True)
    arms = {arm: {} for arm in ARMS}
    errors = []
    for tp, (p, d) in enumerate(zip(baseline, decoded, strict=True)):
        if (
            p["method"] != "Fp8LinearMethod"
            or p["weight_dtype"] != "torch.float8_e4m3fn"
        ):
            raise ValueError(f"unexpected FP8 operator on TP{tp}")
        values, error = replay(weight_shard(Path(model), tp), p, d)
        for arm, value in values.items():
            arms[arm][tp] = value
        error["live_delta_rms"] = rms(d["output"].double() - p["output"].double())
        errors.append(error)
        print("REFERENCE", tp, json.dumps(error), flush=True)

    a.tp, a.tokens, a.ids, a.label = 8, len(ids), work / "prefix.json", "fp8"
    report = {
        "source_run": str(a.run),
        "prefix_sha256": sha,
        "reference_by_tp": errors,
        "arms": {},
        "control_top12_by_layer": {},
    }
    for arm, values in arms.items():
        spec = {
            "stage": "o_proj_tp8_output",
            "prefix_sha256": sha,
            "outputs_by_tp": values,
        }
        path = slices.capture(a, dense1_match=spec)
        if slices.read(path / "server.json")["model_path"] != model:
            raise ValueError("live checkpoint changed")
        for tp, (r, p) in enumerate(zip(rows(path), baseline, strict=True)):
            if (
                (r["tp"], r["input_hash"], r["method"], r["weight_dtype"])
                != (tp, sha, p["method"], p["weight_dtype"])
                or not torch.equal(r["input"], p["input"])
                or not torch.equal(r["original_output"], p["output"])
                or not torch.equal(r["output"], values[tp])
            ):
                raise ValueError(
                    f"{arm} TP{tp}: output intervention or natural repeat failed"
                )
        layers = compare_layers(natural, path, ranks[0]["matrices"], pos, sha)
        if arm in ("pp", "dd"):
            ref = natural if arm == "pp" else all8
            checks = []
            for layer in layers:
                key = f"L{layer['layer']}_moe.route_ids"
                expected = pre_row(ref, key, pos, sha)
                actual = pre_row(path, key, pos, sha)
                checks.append(torch.equal(expected.sort().values, actual.sort().values))
            report["control_top12_by_layer"][arm] = checks
            print(
                "CONTROL_TOP12", arm, report["control_top12_by_layer"][arm], flush=True
            )
        report["arms"][arm] = {"prefill": str(path), "layers": layers}
        for layer in layers[2:5]:
            print("ROUTE", arm, json.dumps(layer, allow_nan=False), flush=True)
    dest = out / "o_proj_scale_routes.json"
    publish(dest, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", dest)


if __name__ == "__main__":
    main()
