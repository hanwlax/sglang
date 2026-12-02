"""Analyze the 896 natural route scores and replay the L4 router on CPU."""

import argparse
import json
from pathlib import Path

import gpqa_route_detail as detail
import torch
from gpqa_long_prefill import publish


def score_changes(pre, dec, watched):
    delta = dec.double() - pre.double()
    experts = {}
    for i in sorted(watched):
        experts[i] = {
            "prefill": detail.rank_score(pre, i),
            "decode": detail.rank_score(dec, i),
            "signed_delta": detail.rank_score(delta, i),
            "abs_delta": detail.rank_score(delta.abs(), i),
        }
    return {"experts": experts, "delta_by_global_id": delta.tolist()}


def error_stats(x):
    return {"rms": detail.rms(x), "max_abs": x.abs().max().item()}


def replay(pre, dec, pre_scores, dec_scores, watched):
    for name in ("weight", "bias", "correction_bias"):
        a, b = pre[name], dec[name]
        if a is None and b is None and name == "bias":
            continue
        if a is None or b is None or a.dtype != b.dtype or not torch.equal(a, b):
            raise ValueError(f"different or missing loaded router {name}")
    if pre["scoring_func"] != "softmax" or dec["scoring_func"] != "softmax":
        raise ValueError("expected LongCat softmax router")
    weight = detail.checked(pre["weight"]).double()
    bias = pre["bias"]
    correction = detail.checked(pre["correction_bias"]).double()
    if weight.ndim != 2 or weight.shape[0] != 896 or correction.shape != (896,):
        raise ValueError("expected replicated weight [896, hidden] and 896 corrections")
    if bias is not None and bias.shape != (896,):
        raise ValueError("unexpected classifier bias layout")

    sides = {}
    reference = {}
    from_logits = {}
    for mode, data, scores in (
        ("prefill", pre, pre_scores),
        ("decode", dec, dec_scores),
    ):
        x = detail.checked(data["input"]).double()
        logits = detail.checked(data["logits"]).double()
        if (
            x.shape != (weight.shape[1],)
            or logits.shape != (896,)
            or scores.shape != (896,)
        ):
            raise ValueError(f"{mode}: missing full input, logits or scores")
        linear = weight @ x
        if bias is not None:
            linear += bias.double()
        reference[mode] = linear.softmax(0) + correction
        from_logits[mode] = logits.softmax(0) + correction
        sides[mode] = {
            "tp": data["tp"],
            "local_row": data["local_row"],
            "rows": data["rows"],
            "logits_minus_linear_reference": error_stats(logits - linear),
            "scores_minus_scored_live_logits": error_stats(scores - from_logits[mode]),
            "scores_minus_full_reference": error_stats(scores - reference[mode]),
            "expert_residuals": {
                i: {
                    "logit_minus_reference": (logits[i] - linear[i]).item(),
                    "score_minus_scored_live_logit": (
                        scores[i] - from_logits[mode][i]
                    ).item(),
                    "score_minus_full_reference": (
                        scores[i] - reference[mode][i]
                    ).item(),
                }
                for i in sorted(watched)
            },
        }

    observed = dec_scores.double() - pre_scores.double()
    input_term = reference["decode"] - reference["prefill"]
    logits_term = from_logits["decode"] - from_logits["prefill"] - input_term
    score_term = observed - (from_logits["decode"] - from_logits["prefill"])
    return {
        "sides": sides,
        "input_delta": error_stats(dec["input"].double() - pre["input"].double()),
        "score_delta_minus_input_term": error_stats(observed - input_term),
        "experts": {
            i: {
                "observed_delta": observed[i].item(),
                "input_term": input_term[i].item(),
                "logits_residual_term": logits_term[i].item(),
                "scoring_residual_term": score_term[i].item(),
                "reference_prefill": detail.rank_score(reference["prefill"], i),
                "reference_decode": detail.rank_score(reference["decode"], i),
            }
            for i in sorted(watched)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("scores", "replay", "upstream", "l3", "combinations")
    )
    parser.add_argument(
        "--work", type=Path, required=True, help="directory with prefix.json"
    )
    parser.add_argument(
        "--run", type=Path, required=True, help="route_detail RUN directory"
    )
    args = parser.parse_args()
    ids, sha, pre, dec, ranks, emitted = detail.load_pair(args.work, args.run)
    pos = len(ids) - 1
    if (pos, ids[-1], ranks[0]["graph_bs"]) != (4095, 444, 8):
        raise ValueError("expected position 4095, input 444 and graph_bs=8")
    print(
        f"VERIFIED DECODE ranks={len(ranks)} position={pos} input={ids[-1]} next={emitted[1]}"
    )
    out = {
        "prefix_sha256": sha,
        "position": pos,
        "input_id": ids[-1],
        "next_id": emitted[1],
        "prefill": str(pre),
        "decode": str(dec),
        "layers": {},
    }

    def pv(key):
        return detail.pre_row(pre, key, pos, sha)

    dv = ranks[0]["matrices"].__getitem__
    for layer, previous in ((3, {557, 888}), (4, {570, 784})):
        ps, pw, pc = detail.route(pv, layer)
        ds, dw, dc = detail.route(dv, layer)
        watched = previous | (pw.keys() ^ dw.keys())
        changes = score_changes(ps, ds, watched)
        out["layers"][layer] = dict(
            changes,
            prefill_cutoff=pc,
            decode_cutoff=dc,
            removed=sorted(pw.keys() - dw.keys()),
            added=sorted(dw.keys() - pw.keys()),
        )
        for i, result in changes["experts"].items():
            print("SCORE", layer, i, json.dumps(result))
        if layer != 4 or args.mode == "scores":
            continue
        path = pre / "router_L4.pt"
        if not path.exists() or "router_replay" not in ranks[0]:
            raise ValueError(
                "replay needs a fresh pair with LONGCAT_CAPTURE_ROUTER_REPLAY=1; use scores for existing runs"
            )
        p = torch.load(path, weights_only=True, map_location="cpu")
        d = ranks[0]["router_replay"]
        if (
            p["input_hash"] != sha
            or (p["tp"], p["rows"], p["local_row"])
            not in (
                (0, len(ids), pos),
                (7, len(ids) // 8, len(ids) // 8 - 1),
            )
            or d["tp"] != 0
            or d["local_row"] != 0
        ):
            raise ValueError("wrong router replay row provenance")
        for record, get in ((p, pv), (d, dv)):
            for field, stage in (("input", "input"), ("logits", "router_logits")):
                if not torch.equal(record[field][:30], get(f"L4_moe.{stage}")):
                    raise ValueError(
                        f"full router {field} disagrees with captured slice"
                    )
        out["replay"] = replay(p, d, ps, ds, watched)
        print("REFERENCE", json.dumps(out["replay"]))
        if args.mode in ("upstream", "l3", "combinations"):
            from gpqa_router_counterfactual import analyze

            split_l3 = args.mode in ("l3", "combinations")
            if split_l3 and "L3_layer.input.wide" not in ranks[0]["matrices"]:
                raise ValueError(
                    "l3 needs a fresh pair with LONGCAT_CAPTURE_L3_RESIDUALS=1"
                )
            out["counterfactual"] = analyze(
                p,
                d,
                pv,
                dv,
                ps,
                ds,
                watched,
                split_l3=split_l3,
                coalitions=args.mode == "combinations",
            )
            if args.mode == "combinations":
                results = out["counterfactual"]["coalitions"]
                print(
                    "MINIMAL_570",
                    json.dumps(results["minimal_bidirectional_570_both_references"]),
                )
                for row in results["trials"]:
                    terms = row["terms"]
                    if (
                        terms in results["minimal_bidirectional_570_both_references"]
                        or terms == ["entering_L3", "across_dense1_and_merge"]
                        or len(terms) == 4
                        and "entering_L3" not in terms
                    ):
                        print("COMBINATION", json.dumps(row, allow_nan=False))
            else:
                print(
                    "L3_SPLIT" if split_l3 else "WIDE",
                    json.dumps(out["counterfactual"], allow_nan=False),
                )
    name = "router_counterfactual" if args.mode == "upstream" else f"router_{args.mode}"
    target = args.run / f"{name}.json"
    publish(target, json.dumps(out, indent=2, allow_nan=False) + "\n")
    print("REPORT", target)


if __name__ == "__main__":
    main()
