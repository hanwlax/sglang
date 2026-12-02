"""Change only the TP2 prefill codes in the archived pp output-row intervention."""

import argparse
import json
import uuid
from pathlib import Path

import activation_slices as slices
import torch
from gpqa_long_prefill import digest, fixed, publish
from gpqa_o_proj_reference import activation_reference, weight_shard
from gpqa_o_proj_scale_routes import rows
from gpqa_route_detail import checked, cutoff, pre_row, rank_score, rms


def corrected_row(w, native, pp):
    _, codes, scale = activation_reference(checked(native["input"]))
    measured = checked(
        native["native_code_bytes"].view(torch.float8_e4m3fn).float()
    ).reshape_as(codes)

    def project(q):
        return checked((w @ (q.double() * scale.double()).flatten()).to(pp.dtype))

    if not torch.equal(project(codes), pp):
        raise ValueError("CPU baseline does not reproduce the archived pp output")
    changed = (measured != codes).nonzero().tolist()
    return project(measured), changed


def read_routes(path, pos, sha):
    sets = []
    for layer in range(8):
        route = pre_row(path, f"L{layer}_moe.route_ids", pos, sha)
        ids = sorted(route.tolist())
        if (
            route.is_floating_point()
            or len(ids) != 12
            or len(set(ids)) != 12
            or ids[0] < 0
            or ids[-1] >= 896
        ):
            raise ValueError(f"invalid L{layer} route")
        sets.append(ids)
    scores = pre_row(path, "L4_moe.selection_scores", pos, sha)
    if not cutoff(scores, sets[4])["topk_valid"]:
        raise ValueError("L4 scores disagree with routing")
    return sets, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", required=True, type=Path, help="completed o_proj_tp2_native run"
    )
    parser.add_argument("--url", default="http://127.0.0.1:10086")
    parser.add_argument("--timeout", type=int, default=3600)
    a = parser.parse_args()
    capture = slices.read(a.run / "tp2_native.json")
    split = slices.read(Path(capture["source"]) / "o_proj_scale_routes.json")
    source = Path(split["source_run"])
    old = slices.read(source / "o_proj_tp8.json")
    ids = fixed(source.parent)
    sha = digest(ids)
    pos = len(ids) - 1
    if (pos, ids[-1]) != (4095, 444) or any(
        r["prefix_sha256"] != sha for r in (capture, split, old)
    ):
        raise ValueError("wrong archived token or history")

    natural_path = Path(old["groups"]["natural"]["prefill"])
    pp_path = Path(split["arms"]["pp"]["prefill"])
    native_path = Path(capture["paths"]["prefill"])
    model = slices.read(natural_path / "server.json")["model_path"]
    for path in (pp_path, natural_path, native_path):
        if (
            slices.read(path / "request.json")["input_ids"] != ids
            or slices.read(path / "server.json")["model_path"] != model
        ):
            raise ValueError(f"different archived checkpoint or prefix: {path}")
    native = torch.load(
        native_path / "attn1_o_proj.pt", weights_only=True, map_location="cpu"
    )
    baseline = rows(natural_path)
    pp = rows(pp_path)
    for tp, (n, p) in enumerate(zip(baseline, pp, strict=True)):
        if (
            (n["tp"], p["tp"], n["input_hash"], p["input_hash"]) != (tp, tp, sha, sha)
            or not torch.equal(n["input"], p["input"])
            or not torch.equal(n["output"], p["original_output"])
        ):
            raise ValueError(f"TP{tp}: archived repeat mismatch")
    if (native["tp"], native["input_hash"]) != (2, sha) or not all(
        torch.equal(native[k], baseline[2][k]) for k in ("input", "output")
    ):
        raise ValueError("different native TP2 endpoint")
    repaired, changed = corrected_row(
        weight_shard(Path(model), 2), native, pp[2]["output"]
    )
    expected = capture["endpoints"]["prefill"]
    if (
        changed
        != [[item["block"], item["column"]] for item in expected["changed_code_values"]]
        or rms(repaired.double() - native["output"].double())
        != expected["native_codes"]["rms"]
    ):
        raise ValueError(
            "changed codes or corrected output differ from the native report"
        )
    actual = {i: r["output"] for i, r in enumerate(baseline)}
    reference = {i: r["output"] for i, r in enumerate(pp)}
    natural_routes, natural_scores = read_routes(natural_path, pos, sha)
    pp_routes, pp_scores = read_routes(pp_path, pos, sha)
    a.tp, a.tokens, a.ids, a.label = 8, len(ids), source.parent / "prefix.json", "fp8"
    out = source.parent / ("o_proj_pp_repair_" + uuid.uuid4().hex[:12])
    out.mkdir()
    print("RUN", out, "TP2_CHANGED", changed, flush=True)
    report = {
        "native_run": str(a.run),
        "prefix_sha256": sha,
        "changed_codes": changed,
        "arms": {},
    }
    for name, values in (
        ("natural_control", actual),
        ("pp_control", reference),
        ("pp_repaired", {**reference, 2: repaired}),
    ):
        path = slices.capture(
            a,
            dense1_match={
                "stage": "o_proj_tp8_output",
                "prefix_sha256": sha,
                "outputs_by_tp": values,
            },
        )
        if slices.read(path / "server.json")["model_path"] != model:
            raise ValueError("live checkpoint changed")
        for tp, r in enumerate(rows(path)):
            if (
                (r["tp"], r["input_hash"]) != (tp, sha)
                or not torch.equal(r["input"], baseline[tp]["input"])
                or not torch.equal(r["original_output"], actual[tp])
                or not torch.equal(r["output"], values[tp])
            ):
                raise ValueError(f"{name} TP{tp}: local output replay failed")
        routes, scores = read_routes(path, pos, sha)
        row = {
            "path": str(path),
            "top12_equal_natural": [
                x == y for x, y in zip(routes, natural_routes, strict=True)
            ],
            "top12_equal_pp": [x == y for x, y in zip(routes, pp_routes, strict=True)],
            "L2_removed_vs_natural": sorted(set(natural_routes[2]) - set(routes[2])),
            "L2_added_vs_natural": sorted(set(routes[2]) - set(natural_routes[2])),
            "L4_ranks": {i: rank_score(scores, i) for i in (570, 784)},
            "L4_score_delta_rms_vs_natural": rms(
                scores.double() - natural_scores.double()
            ),
            "L4_score_delta_rms_vs_pp": rms(scores.double() - pp_scores.double()),
        }
        report["arms"][name] = row
        print("ROUTE", name, json.dumps(row, allow_nan=False), flush=True)
    dest = out / "pp_repair.json"
    publish(dest, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", dest)


if __name__ == "__main__":
    main()
