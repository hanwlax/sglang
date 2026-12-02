"""Match L1 dense1 operator input rows on TP0 at position 4095."""

import argparse
import json
import uuid
from pathlib import Path

import activation_slices as slices
import gpqa_fixed_decode as decode
import torch
from gpqa_long_prefill import digest, fixed, publish
from gpqa_route_detail import checked, rms


def analyze(d, p, m):
    for key in ("pid", "method", "weight_dtype"):
        if not d[key] == p[key] == m[key]:
            raise ValueError(f"worker or projection changed: {key}")
    if p["input_shape"] != m["input_shape"] or p["input_shape"][0] != 4096:
        raise ValueError("prefill shape changed or does not cover the full history")
    for side in (d, p, m):
        if side["output_shape"][0] != side["input_shape"][0]:
            raise ValueError("projection input and output rows are sharded differently")
    for key in ("input", "output"):
        tensors = [side[key] for side in (d, p, m)]
        if (
            tensors[0].ndim != 1
            or not tensors[0].is_floating_point()
            or any(
                x.shape != tensors[0].shape or x.dtype != tensors[0].dtype
                for x in tensors
            )
        ):
            raise ValueError(f"incompatible {key} rows")
        for x in tensors:
            checked(x)
    if not torch.equal(d["input"], m["input"]) or not torch.equal(
        p["input"], p["original"]
    ):
        raise ValueError("projection inputs failed exact matching")
    delta = d["output"].double() - p["output"].double()
    input_term = m["output"].double() - p["output"].double()
    execution_term = d["output"].double() - m["output"].double()

    def stats(s):
        total = delta[s]
        denom = total.dot(total).item()

        def term(x):
            return {
                "rms": rms(x[s]),
                "projection": x[s].dot(total).item() / denom if denom else None,
            }

        return {
            "natural_delta_rms": rms(total),
            "prefill_output_rms": rms(p["output"][s]),
            "input_term": term(input_term),
            "matched_path_term": term(execution_term),
            "closure_rms": rms(total - input_term[s] - execution_term[s]),
        }

    return {
        "method": d["method"],
        "weight_dtype": d["weight_dtype"],
        "prefill_input_shape": p["input_shape"],
        "decode_input_shape": d["input_shape"],
        "output_width": delta.numel(),
        "natural_input_delta_rms": rms(d["input"].double() - p["input"].double()),
        "prefill_repeat_input_rms": rms(p["input"].double() - m["original"].double()),
        "first30": stats(slice(30)),
        "full": stats(slice(None)),
    }


def upstream_result(decode_rows, prefills):
    gate, act = "gate_up_proj", "act_fn"
    natural, gate_match, act_match = (prefills[name] for name in ("natural", gate, act))
    for records in (decode_rows, natural, gate_match):
        if not torch.equal(records[gate]["output"], records[act]["input"]):
            raise ValueError("gate_up output differs from the observed SwiGLU input")
    if not torch.equal(act_match[gate]["output"], act_match[act]["original"]):
        raise ValueError("wrong pre-intervention SwiGLU input")
    result = {}
    for stage, experiment in ((gate, gate_match), (act, act_match)):
        result[stage] = analyze(decode_rows[stage], natural[stage], experiment[stage])
    # All effects below are in the same 1536-dimensional activation output space.
    outputs = [
        r[act]["output"].double() for r in (natural, gate_match, act_match, decode_rows)
    ]
    total = outputs[-1] - outputs[0]
    energy = total.dot(total).item()
    terms = {}
    for name, left, right in zip(
        ("gate_input", "gate_path", "activation_path"),
        outputs[:-1],
        outputs[1:],
        strict=True,
    ):
        shift = right - left
        terms[name] = {
            "rms": rms(shift),
            "projection": shift.dot(total).item() / energy if energy else None,
        }
    result["activation_output"] = {"natural_delta_rms": rms(total), "terms": terms}
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--url", default="http://127.0.0.1:10086")
    cli.add_argument("--timeout", type=int, default=3600)
    cli.add_argument(
        "--upstream",
        action="store_true",
        help="Match gate_up_proj and SwiGLU in two independent prefills",
    )
    a = cli.parse_args()
    ids = fixed(a.work)
    if (len(ids), ids[-1]) != (4096, 444):
        raise ValueError("expected the verified 4096-token generic prefix")
    sha = digest(ids)
    a.label, a.tp, a.tokens, a.ids = "fp8", 8, len(ids), a.work / "prefix.json"
    run = a.work / ("dense1_match_" + uuid.uuid4().hex[:12])
    run.mkdir()
    print("RUN", run, flush=True)
    decode.capture(a, ids, run, lengths=(len(ids),))
    dec = Path((run / "fp8-4096.path").read_text().strip())
    ranks, info, _ = decode.verify(dec, "fp8", ids)
    stages = ("gate_up_proj", "act_fn") if a.upstream else ("dense1_projection",)
    if ranks[0]["graph_bs"] != 8 or any(k not in ranks[0] for k in stages):
        mode = "upstream" if a.upstream else "1"
        raise ValueError(
            f"expected graph_bs=8 with LONGCAT_CAPTURE_DENSE1_MATCH={mode} on startup"
        )
    d = {stage: ranks[0][stage] for stage in stages}
    del ranks
    rows, paths = {}, {}
    for name in ("natural", *stages):
        input_row = None if name == "natural" else d[name]["input"]
        path = slices.capture(
            a, dense1_match={"prefix_sha256": sha, "input": input_row, "stage": name}
        )
        paths["matched" if not a.upstream and name != "natural" else name] = str(path)
        if slices.read(path / "server.json")["model_path"] != info["model_path"]:
            raise ValueError("different checkpoint")
        rows[name] = {}
        for stage in stages:
            row = torch.load(
                path / f"{stage}.pt", map_location="cpu", weights_only=True
            )
            if row["input_hash"] != sha:
                raise ValueError("different captured prefix")
            rows[name][stage] = row
    if a.upstream:
        result = upstream_result(d, rows)
    else:
        stage = stages[0]
        result = analyze(d[stage], rows["natural"][stage], rows[stage][stage])
    print("MATCH", json.dumps(result, allow_nan=False))
    result.update(
        prefix_sha256=sha, decode=str(dec), prefill=paths, model=info["model_path"]
    )
    target = run / "dense1_match.json"
    publish(target, json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("REPORT", target)


if __name__ == "__main__":
    main()
