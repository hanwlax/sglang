"""Cross live E4M3 code rows and block scales at the L0 attn1 O GEMM on TP8."""

import argparse
import json
import uuid
from pathlib import Path

import activation_slices as slices
import gpqa_fixed_decode as decode
import torch
from gpqa_long_prefill import digest, fixed, publish
from gpqa_o_proj_pp_repair import read_routes
from gpqa_o_proj_scale_routes import rows
from gpqa_route_detail import rank_score, rms

CODES = "native_code_bytes"
SCALES = "native_scales"
ARMS = {
    "prefill": (),
    "both_decode": (CODES, SCALES),
    "decode_codes": (CODES,),
    "decode_scales": (SCALES,),
}


def check_local(observed, pre, dec, repeat, selected, sha):
    gaps = []
    for tp, (r, p, d, base) in enumerate(zip(observed, pre, dec, repeat, strict=True)):
        if (
            (r["tp"], r["pid"], r["input_hash"]) != (tp, d["pid"], sha)
            or not torch.equal(r["input"], p["input"])
            or not torch.equal(r["original"], p["input"])
        ):
            raise ValueError(f"TP{tp}: prefill input or worker changed")
        for key in (CODES, SCALES):
            expected = d[key] if key in selected else base[key]
            if not torch.equal(r[key], base[key]) or not torch.equal(
                r["used_" + key], expected
            ):
                raise ValueError(f"TP{tp}: unexpected {key} at GEMM")
        gaps.append(
            {
                "to_prefill": rms(r["output"].double() - p["output"].double()),
                "to_decode": rms(r["output"].double() - d["output"].double()),
            }
        )
    return gaps


def endpoint_issues(tp, current, archived):
    issues = {}
    if current.get("tp") != tp:
        issues["tp"] = {"expected": tp, "actual": current.get("tp")}
    for key, shape, dtype in (
        (CODES, (1024,), torch.uint8),
        (SCALES, (8,), torch.float32),
    ):
        x = current.get(key)
        if not isinstance(x, torch.Tensor):
            issues[key] = "missing tensor"
        elif x.shape != shape or x.dtype != dtype:
            issues[key] = {
                "expected_shape": shape,
                "shape": list(x.shape),
                "expected_dtype": str(dtype),
                "dtype": str(x.dtype),
            }
    for key in ("input", "output"):
        x, ref = current.get(key), archived.get(key)
        if not isinstance(x, torch.Tensor) or not isinstance(ref, torch.Tensor):
            issues[key] = {
                "current_tensor": isinstance(x, torch.Tensor),
                "archived_tensor": isinstance(ref, torch.Tensor),
            }
        elif not torch.equal(x, ref):
            detail = {
                "shape": list(x.shape),
                "archived_shape": list(ref.shape),
                "dtype": str(x.dtype),
                "archived_dtype": str(ref.dtype),
            }
            if x.shape == ref.shape:
                delta = x.double() - ref.double()
                detail["different_channels"] = int((x != ref).sum())
                if torch.isfinite(delta).all():
                    detail.update(rms=rms(delta), max_abs=delta.abs().max().item())
                else:
                    detail["nonfinite_deltas"] = int((~torch.isfinite(delta)).sum())
            issues[key] = detail
    return issues


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--run",
        type=Path,
        required=True,
        help="original o_proj_tp8 run with natural and all8 prefills",
    )
    cli.add_argument(
        "--inspect-decode",
        type=Path,
        metavar="DECODE_DIR",
        help="compare an existing lcdecode archive on CPU and exit without sending requests",
    )
    cli.add_argument("--url", default="http://127.0.0.1:10086")
    cli.add_argument("--timeout", type=int, default=3600)
    a = cli.parse_args()
    old = slices.read(a.run / "o_proj_tp8.json")
    work = a.run.parent
    ids = fixed(work)
    sha = digest(ids)
    if (len(ids), ids[-1], sha) != (4096, 444, old["prefix_sha256"]):
        raise ValueError("different history")
    natural, all8 = (
        Path(old["groups"][name]["prefill"]) for name in ("natural", "all8")
    )
    old_ranks, info, tokens = decode.verify(Path(old["decode"]), "fp8", ids)
    model = info["model_path"]
    if a.inspect_decode is not None:
        dec_path = a.inspect_decode
    else:
        for path in (natural, all8):
            if (
                slices.read(path / "request.json")["input_ids"] != ids
                or slices.read(path / "server.json")["model_path"] != model
            ):
                raise ValueError("different archived prefill history or checkpoint")
        p = rows(natural)
        controls = {
            name: read_routes(path, len(ids) - 1, sha)
            for name, path in (("prefill", natural), ("both_decode", all8))
        }
        out = work / ("o_proj_native_cross_" + uuid.uuid4().hex[:12])
        out.mkdir()
        print("RUN", out, flush=True)
        a.tp, a.label, a.tokens, a.ids = 8, "fp8", len(ids), work / "prefix.json"
        decode.capture(a, ids, out, lengths=(4096,))
        dec_path = Path((out / "fp8-4096.path").read_text().strip())
    ranks, new_info, new_tokens = decode.verify(dec_path, "fp8", ids)
    if (
        ranks[0]["graph_bs"] != 8
        or tokens != new_tokens
        or tokens != [444, 126640]
        or new_info["model_path"] != model
    ):
        raise ValueError("decode witness differs")
    dec = []
    failures = []
    for tp, rank in enumerate(ranks):
        d = rank.get("attn1_o_proj", {})
        issues = endpoint_issues(tp, d, old_ranks[tp].get("attn1_o_proj", {}))
        if issues:
            failures.append(tp)
        if issues or a.inspect_decode is not None:
            print(
                "ENDPOINT",
                tp,
                json.dumps(issues or {"equal": True}, allow_nan=False),
                flush=True,
            )
        dec.append(d)
    if a.inspect_decode is not None:
        print(
            "DECODE_COMPARE",
            json.dumps(
                {
                    "archive": old["decode"],
                    "current": str(dec_path),
                    "mismatched_tp": failures,
                }
            ),
        )
        return
    if failures:
        raise ValueError(
            f"decode endpoint mismatch on TP ranks {failures}; see ENDPOINT details"
        )
    live_ids = sorted(ranks[0]["matrices"]["L4_moe.route_ids"].tolist())
    report = {
        "source": str(a.run),
        "prefix_sha256": sha,
        "decode": str(dec_path),
        "arms": {},
    }
    dest = out / "native_cross.json"
    for name, selected in ARMS.items():
        path = slices.capture(
            a,
            dense1_match={
                "stage": "o_proj_tp8_operands",
                "prefix_sha256": sha,
                "operands_by_tp": {
                    i: {key: d[key] for key in selected} for i, d in enumerate(dec)
                },
            },
        )
        observed = rows(path)
        if slices.read(path / "server.json")["model_path"] != model:
            raise ValueError("different live prefill model")
        if name == "prefill":
            baseline = observed
        gaps = check_local(observed, p, dec, baseline, selected, sha)
        routes, scores = read_routes(path, len(ids) - 1, sha)
        row = {
            "path": str(path),
            "local_output_gap_by_tp": gaps,
            "L4_matches_decode": routes[4] == live_ids,
            "L4_removed_vs_natural": sorted(
                set(controls["prefill"][0][4]) - set(routes[4])
            ),
            "L4_added_vs_natural": sorted(
                set(routes[4]) - set(controls["prefill"][0][4])
            ),
            "L4_ranks": {i: rank_score(scores, i) for i in (570, 784)},
            "L4_scores_rms_vs_decode": rms(
                scores.double()
                - ranks[0]["matrices"]["L4_moe.selection_scores"].double()
            ),
        }
        report["arms"][name] = row
        if name in controls:
            sets, ref = controls[name]
            side = "to_prefill" if name == "prefill" else "to_decode"
            row["control_equal"] = {
                "all_local_outputs": all(g[side] == 0 for g in gaps),
                "top12_by_layer": [r == s for r, s in zip(routes, sets, strict=True)],
                "L4_scores": torch.equal(scores, ref),
            }
            print("CONTROL", name, json.dumps(row["control_equal"]), flush=True)
        print("CROSS", name, json.dumps(row, allow_nan=False), flush=True)
    publish(dest, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", dest)


if __name__ == "__main__":
    main()
