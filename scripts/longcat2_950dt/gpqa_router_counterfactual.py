"""Fixed-row CPU interventions at the L4 pre-normalization residual."""

from itertools import combinations

import gpqa_route_detail as detail
import torch


def components(get, width, split_l3=False):
    def wide(key):
        v = detail.checked(get(key + ".wide"))
        if v.shape != (width,) or not torch.equal(v[:30], get(key)):
            raise ValueError(f"wrong full hidden row for {key}")
        return v.double()

    moe = wide("L3_moe.branch_with_identity")
    output = wide("L3_layer.output")
    before = wide("L4_attn0.input.residual")
    after = wide("L4_moe.input.residual")
    if split_l3:
        incoming = wide("L3_layer.input")
        post_attn0 = wide("L3_moe.input.residual")
        post_dense0 = wide("L3_attn1.input.residual")
        post_attn1 = wide("L3_dense1.input.residual")
        return after, {
            "entering_L3": incoming,
            "across_attn0": post_attn0 - incoming,
            "across_dense0": post_dense0 - post_attn0,
            "across_attn1": post_attn1 - post_dense0,
            "across_dense1_and_merge": (output - moe) - post_attn1,
        }
    _, weights, cutoff = detail.route(get, 3)
    if not cutoff["topk_valid"]:
        raise ValueError("L3 runtime selection is inconsistent with captured scores")
    identity = wide("L3_moe.input") * sum(w for i, w in weights.items() if i >= 768)
    return after, {
        "L3_identity": identity,
        "L3_moe_minus_identity": moe - identity,
        "L3_output_minus_moe": output - moe,
        "L3_to_L4_handoff": before - output,
        "L4_attn0_residual_increment": after - before,
    }


def coalition_trials(shifts, pre, dec, p, d, norm, score_input, rank, watched):
    names = tuple(shifts)
    minimal = []
    trials = []
    pre_offset = p["input"].double() - norm(pre)
    dec_offset = d["input"].double() - norm(dec)
    for size in range(len(names) + 1):
        for subset in combinations(names, size):
            shift = sum((shifts[name] for name in subset), torch.zeros_like(pre))
            added = norm(pre + shift)
            removed = norm(dec - shift)
            row = {"terms": list(subset)}
            agrees = True
            for ref, x, y in (
                ("fp64", added, removed),
                ("endpoint_adjusted", added + pre_offset, removed + dec_offset),
            ):
                a, b = score_input(x), score_input(y)
                row[ref] = {
                    i: {"add": rank(a, i), "remove": rank(b, i)}
                    for i in sorted(watched)
                }
                item = row[ref][570]
                agrees = (
                    agrees
                    and item["add"]["margin_vs_12th_other"] > 0
                    and item["remove"]["margin_vs_12th_other"] < 0
                )
            trials.append(row)
            # Increasing subset size puts every proper subset before its supersets.
            if agrees and not any(set(s).issubset(subset) for s in minimal):
                minimal.append(list(subset))
    return {"minimal_bidirectional_570_both_references": minimal, "trials": trials}


def analyze(
    p, d, pv, dv, observed_p, observed_d, watched, *, split_l3=False, coalitions=False
):
    if "norm_weight" not in p or "norm_weight" not in d:
        raise ValueError(
            "upstream requires a fresh pair with LONGCAT_CAPTURE_UPSTREAM_REPLAY=1"
        )
    gamma = detail.checked(p["norm_weight"]).double()
    eps = p["norm_eps"]
    if (
        not torch.equal(p["norm_weight"], d["norm_weight"])
        or eps != d["norm_eps"]
        or not eps > 0
    ):
        raise ValueError("different or invalid RMSNorm parameters")
    weight = p["weight"].double()
    if gamma.shape != (weight.shape[1],):
        raise ValueError("wrong post-attention RMSNorm width")
    correction = p["correction_bias"].double()
    bias = p["bias"]

    def norm(x):
        return x * torch.rsqrt(x.square().mean() + eps) * gamma

    def score_input(hidden):
        logits = weight @ hidden
        if bias is not None:
            logits += bias.double()
        return detail.checked(logits.softmax(0) + correction)

    def scores(x):
        return score_input(norm(x))

    def rank(scores, i):
        stats = detail.rank_score(scores, i)
        if split_l3:
            others = torch.cat((scores[:i], scores[i + 1 :]))
            stats["margin_vs_12th_other"] = (
                scores[i] - others.topk(12).values[-1]
            ).item()
        return stats

    pre, pre_parts = components(pv, gamma.numel(), split_l3)
    dec, dec_parts = components(dv, gamma.numel(), split_l3)
    sp, sd = scores(pre), scores(dec)
    meta = {"channels": gamma.numel(), "endpoints": {}, "experiments": {}}
    for label, x, data, ref, observed in (
        ("prefill", pre, p, sp, observed_p),
        ("decode", dec, d, sd, observed_d),
    ):
        meta["endpoints"][label] = {
            "norm_output_error_rms": detail.rms(norm(x) - data["input"].double()),
            "max_abs_score_error": (ref - observed).abs().max().item(),
            "experts": {
                i: {
                    "reference": rank(ref, i),
                    "observed": rank(observed, i),
                }
                for i in sorted(watched)
            },
        }
    shifts = {k: dec_parts[k] - pre_parts[k] for k in pre_parts}
    if split_l3:
        # Independent parent endpoint, before adding it as an overlapping trial.
        def non_moe(get):
            return (
                get("L3_layer.output.wide").double()
                - get("L3_moe.branch_with_identity.wide").double()
            )

        parent = non_moe(dv) - non_moe(pv)
        meta["l3_non_moe_split_error_rms"] = detail.rms(parent - sum(shifts.values()))
        if coalitions:
            if any(
                rank(s, 570)["margin_vs_12th_other"] >= 0 for s in (sp, observed_p)
            ) or any(
                rank(s, 570)["margin_vs_12th_other"] <= 0 for s in (sd, observed_d)
            ):
                raise ValueError(
                    "expected expert 570 strictly outside/inside top-12 at prefill/decode"
                )
            meta["coalitions"] = coalition_trials(
                shifts, pre, dec, p, d, norm, score_input, rank, watched
            )
            return meta
        shifts["L3_output_minus_moe"] = parent
    else:
        meta["sum_of_shifts_error_rms"] = detail.rms((dec - pre) - sum(shifts.values()))
        # The aggregate MoE trial overlaps the first two trials.
        shifts["L3_moe_total"] = shifts["L3_identity"] + shifts["L3_moe_minus_identity"]

    for name, shift in shifts.items():
        added = scores(pre + shift)
        reverted = scores(dec - shift)
        meta["experiments"][name] = {
            i: {
                "add_to_prefill_delta": (added[i] - sp[i]).item(),
                "add_to_prefill_rank": rank(added, i),
                "remove_from_decode_drop": (sd[i] - reverted[i]).item(),
                "remove_from_decode_rank": rank(reverted, i),
            }
            for i in sorted(watched)
        }
    return meta
