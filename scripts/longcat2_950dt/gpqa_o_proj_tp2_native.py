"""Capture TP2's actual L0 attn1 O-projection operands at the two fixed endpoints."""

import argparse
import json
import uuid
from pathlib import Path

import activation_slices as slices
import gpqa_fixed_decode as decode
import torch
from gpqa_long_prefill import digest, fixed, publish
from gpqa_o_proj_reference import BLOCK, activation_reference, weight_shard
from gpqa_route_detail import checked, rms


def analyze(weight, row):
    x, y = row["input"], checked(row["output"])
    raw = row["native_code_bytes"]
    scales = checked(row["native_scales"])
    if (
        raw.dtype != torch.uint8
        or raw.shape != x.shape
        or scales.dtype != torch.float32
        or scales.shape != (x.numel() // BLOCK,)
    ):
        raise ValueError("unexpected native code or scale layout")
    codes = checked(raw.view(torch.float8_e4m3fn).float()).reshape(-1, BLOCK)
    _, base_codes, base_scales = activation_reference(checked(x))
    base_scales = base_scales.flatten()
    peak = x.double().reshape(-1, BLOCK).abs().amax(1)
    changed = (codes != base_codes).nonzero().tolist()
    result = {
        "native_scale_values": scales.tolist(),
        "cpu_scale_values": base_scales.tolist(),
        "changed_scales": int((scales != base_scales).sum()),
        "changed_code_values": [
            {
                "block": b,
                "column": c,
                "x": x[b * BLOCK + c].item(),
                "native": codes[b, c].item(),
                "cpu": base_codes[b, c].item(),
                "input_at_midpoint_of_two_codes_with_cpu_amax": bool(
                    x[b * BLOCK + c].double() * 896
                    == (codes[b, c].double() + base_codes[b, c].double()) * peak[b]
                ),
            }
            for b, c in changed
        ],
    }
    for name, q, s in (
        ("cpu", base_codes, base_scales),
        ("native_codes", codes, base_scales),
        ("native_scales", base_codes, scales),
        ("native_both", codes, scales),
    ):
        operands = (q.double() * s.double()[:, None]).flatten()
        pred = checked((weight @ operands).to(y.dtype))
        err = pred.double() - y.double()
        result[name] = {
            "exact": int((err == 0).sum()),
            "rms": rms(err),
            "max_abs": err.abs().max().item(),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, required=True, help="completed o_proj_scale_routes run"
    )
    parser.add_argument("--url", default="http://127.0.0.1:10086")
    parser.add_argument("--timeout", type=int, default=3600)
    a = parser.parse_args()
    split = slices.read(a.run / "o_proj_scale_routes.json")
    source = Path(split["source_run"])
    work = source.parent
    original = slices.read(source / "o_proj_tp8.json")
    ids = fixed(work)
    sha = digest(ids)
    if (
        (len(ids), ids[-1]) != (4096, 444)
        or sha != split["prefix_sha256"]
        or sha != original["prefix_sha256"]
    ):
        raise ValueError("different history")
    natural = Path(original["groups"]["natural"]["prefill"])
    p0 = torch.load(
        natural / "attn1_o_proj_TP2.pt", map_location="cpu", weights_only=True
    )
    old_ranks, old_info, old_tokens = decode.verify(
        Path(original["decode"]), "fp8", ids
    )
    d0 = old_ranks[2]["attn1_o_proj"]
    if (
        p0["tp"] != 2
        or p0["input_hash"] != sha
        or p0["pid"] != d0["pid"]
        or old_tokens != [444, 126640]
    ):
        raise ValueError("different archived projection")
    out = work / ("o_proj_tp2_native_" + uuid.uuid4().hex[:12])
    out.mkdir()
    print("RUN", out, flush=True)
    a.tp, a.tokens, a.ids, a.label = 8, len(ids), work / "prefix.json", "fp8"
    decode.capture(a, ids, out, lengths=(4096,))
    dec = Path((out / "fp8-4096.path").read_text().strip())
    ranks, info, tokens = decode.verify(dec, "fp8", ids)
    d = ranks[2].get("attn1_o_proj", {})
    if not {"native_code_bytes", "native_scales"} <= d.keys():
        raise ValueError(
            "restart FP8 launcher with LONGCAT_CAPTURE_DENSE1_MATCH=o_proj_tp2_native and updated probe code"
        )
    if (
        ranks[2]["graph_bs"] != 8
        or tokens != old_tokens
        or info["model_path"] != old_info["model_path"]
        or not all(torch.equal(d[k], d0[k]) for k in ("input", "output"))
    ):
        raise ValueError("decode endpoint differs from archive")
    weight = weight_shard(Path(info["model_path"]), 2)
    report = {
        "source": str(a.run),
        "prefix_sha256": sha,
        "decode_path": str(dec),
        "paths": {},
        "endpoints": {},
    }
    records = {"decode": d}
    for name, value in (("prefill", None), ("matched_prefill", d["input"])):
        path = slices.capture(
            a,
            dense1_match={
                "stage": "attn1_o_proj",
                "prefix_sha256": sha,
                "input": value,
            },
        )
        r = torch.load(path / "attn1_o_proj.pt", map_location="cpu", weights_only=True)
        if (
            (r["pid"], r["tp"], r["input_hash"]) != (d["pid"], 2, sha)
            or slices.read(path / "server.json")["model_path"] != info["model_path"]
            or not torch.equal(r["original"], p0["input"])
            or not torch.equal(r["input"], p0["input"] if value is None else value)
            or (value is None and not torch.equal(r["output"], p0["output"]))
        ):
            raise ValueError(f"{name}: natural repeat or input witness failed")
        records[name] = r
        report["paths"][name] = str(path)
    for name, r in records.items():
        result = analyze(weight, r)
        if name in ("prefill", "decode"):
            arm = "pp" if name == "prefill" else "dd"
            old = split["reference_by_tp"][2][arm]
            if (result["cpu"]["exact"], result["cpu"]["rms"]) != (
                old["exact_channels"],
                old["error_rms"],
            ):
                raise ValueError("CPU reference differs from prior experiment")
        report["endpoints"][name] = result
        summary = dict(result)
        changes = summary.pop("changed_code_values")
        summary.update(changed_codes=len(changes), first_code_changes=changes[:12])
        print("NATIVE", name, json.dumps(summary, allow_nan=False), flush=True)
    matched = records["matched_prefill"]
    equal = {
        key: torch.equal(matched[key], d[key])
        for key in ("input", "native_code_bytes", "native_scales", "output")
    }
    report["matched_prefill_vs_decode_equal"] = equal
    print("SAME_INPUT", json.dumps(equal), flush=True)
    dest = out / "tp2_native.json"
    publish(dest, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", dest)


if __name__ == "__main__":
    main()
