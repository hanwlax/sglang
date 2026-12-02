"""Follow the archived TP6 O-input intervention through the fixed token's later layers."""

import argparse
import json
from pathlib import Path

import activation_slices as slices
import gpqa_fixed_decode as decode
import torch
from gpqa_dense1_trace import hidden
from gpqa_l0_tp_sum import partial
from gpqa_long_prefill import digest, publish
from gpqa_route_detail import checked, cutoff, pre_row, rank_score, rms


def distances(p, m, d):
    target = d - p
    base = rms(target)
    remaining = rms(d - m)
    return {
        "natural_gap_rms": base,
        "matched_gap_rms": remaining,
        "remaining_ratio": remaining / base if base else None,
        "intervention_rms": rms(m - p),
    }


def routing(triples, layer):
    ids = triples(f"L{layer}_moe.route_ids")
    weights = triples(f"L{layer}_moe.route_weights")
    sets, vectors = [], []
    for row, weight in zip(ids, weights, strict=True):
        if (
            row.shape != (12,)
            or row.is_floating_point()
            or len(set(row.tolist())) != 12
            or row.min() < 0
            or row.max() >= 896
        ):
            raise ValueError(f"L{layer}: invalid selected expert IDs")
        if weight.shape != row.shape:
            raise ValueError(f"L{layer}: invalid selected expert weights")
        vector = torch.zeros(896, dtype=torch.float64)
        vector[row.long()] = checked(weight).double()
        sets.append(set(row.tolist()))
        vectors.append(vector)
    p, m, d = sets
    return {
        "natural_to_matched_removed": sorted(p - m),
        "natural_to_matched_added": sorted(m - p),
        "decode_only_vs_natural": sorted(d - p),
        "decode_only_vs_matched": sorted(d - m),
        "matched_only_vs_decode": sorted(m - d),
        "route_weight_distances": distances(*vectors),
    }


def compare_layers(pre, matched, matrices, pos, sha):
    def triples(key):
        return (
            pre_row(pre, key, pos, sha),
            pre_row(matched, key, pos, sha),
            matrices[key],
        )

    layers = []
    for layer in range(decode.LAYERS):
        row = {
            "layer": layer,
            "route": routing(triples, layer),
            "output_first30": distances(
                *(hidden(x) for x in triples(f"L{layer}_layer.output"))
            ),
        }
        score_key = f"L{layer}_moe.selection_scores"
        if layer in (3, 4) and score_key in matrices:
            row["ranks"] = {}
            route_ids = triples(f"L{layer}_moe.route_ids")
            for label, scores, selected in zip(
                ("natural", "matched", "decode"),
                triples(score_key),
                route_ids,
                strict=True,
            ):
                if not cutoff(scores, selected.tolist())["topk_valid"]:
                    raise ValueError(
                        "captured scores do not explain the selected experts"
                    )
                row["ranks"][label] = {
                    i: rank_score(scores, i)
                    for i in ((557, 888) if layer == 3 else (570, 784))
                }
        layers.append(row)
    return layers


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    run = cli.parse_args().run
    match = slices.read(run / "attn1_o_proj_match.json")
    pre, matched = (Path(match["prefill"][k]) for k in ("natural", "matched"))
    ids = slices.read(pre / "request.json")["input_ids"]
    sha = digest(ids)
    dec = Path(match["decode"])
    ranks, info, _ = decode.verify(dec, "fp8", ids)
    if (
        (len(ids), ids[-1], ranks[0]["graph_bs"], match["stage"], match["tp"])
        != (4096, 444, 8, "L0_self_attn.1.o_proj", 6)
        or slices.read(matched / "request.json")["input_ids"] != ids
        or sha != match["prefix_sha256"]
    ):
        raise ValueError("wrong capture identity")
    d = ranks[6]["attn1_o_proj"]
    records = []
    for path in (pre, matched):
        r = torch.load(path / "attn1_o_proj.pt", map_location="cpu", weights_only=True)
        if (r["pid"], r["tp"], r["input_hash"]) != (d["pid"], 6, sha) or slices.read(
            path / "server.json"
        )["model_path"] != info["model_path"]:
            raise ValueError("projection worker or checkpoint changed")
        records.append(r)
    p, m = records
    if not (
        torch.equal(p["original"], p["input"])
        and torch.equal(p["input"], m["original"])
        and torch.equal(m["input"], d["input"])
        and torch.equal(m["output"], d["output"])
    ):
        raise ValueError("full-width intervention witness failed")
    pos = len(ids) - 1
    local_changes = []
    for rank in ranks:
        before, after = [
            partial(path, rank, "L0_attn1.local_output", pos, sha)
            for path in (pre, matched)
        ]
        if before is None or after is None:
            raise ValueError("missing local output witness")
        local_changes.append(rms(after[0] - before[0]))
    print("LOCAL_SHIFT", local_changes)

    layers = compare_layers(pre, matched, ranks[0]["matrices"], pos, sha)
    for row in layers:
        print("DOWNSTREAM", json.dumps(row, allow_nan=False))
    report = {
        "prefix_sha256": sha,
        "position": pos,
        "natural": str(pre),
        "matched": str(matched),
        "decode": str(dec),
        "local_shift_rms_by_tp_first30": local_changes,
        "layers": layers,
    }
    out = run / "o_proj_downstream.json"
    publish(out, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", out)


if __name__ == "__main__":
    main()
