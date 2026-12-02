"""Fixed-row CPU interventions at the L4 pre-normalization residual."""

import gpqa_route_detail as detail
import torch


def components(get, width):
    def wide(key):
        v = detail.checked(get(key + ".wide"))
        if v.shape != (width,) or not torch.equal(v[:30], get(key)):
            raise ValueError(f"wrong full hidden row for {key}")
        return v.double()

    moe = wide("L3_moe.branch_with_identity")
    output = wide("L3_layer.output")
    before = wide("L4_attn0.input.residual")
    after = wide("L4_moe.input.residual")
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


def analyze(p, d, pv, dv, observed_p, observed_d, watched):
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

    def scores(x):
        logits = weight @ norm(x)
        if bias is not None:
            logits += bias.double()
        return detail.checked(logits.softmax(0) + correction)

    pre, pre_parts = components(pv, gamma.numel())
    dec, dec_parts = components(dv, gamma.numel())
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
                    "reference": detail.rank_score(ref, i),
                    "observed": detail.rank_score(observed, i),
                }
                for i in sorted(watched)
            },
        }
    shifts = {k: dec_parts[k] - pre_parts[k] for k in pre_parts}
    meta["sum_of_shifts_error_rms"] = detail.rms((dec - pre) - sum(shifts.values()))
    # The aggregate MoE trial overlaps the first two trials.
    shifts["L3_moe_total"] = shifts["L3_identity"] + shifts["L3_moe_minus_identity"]
    for name, shift in shifts.items():
        added = scores(pre + shift)
        reverted = scores(dec - shift)
        meta["experiments"][name] = {
            i: {
                "add_to_prefill_delta": (added[i] - sp[i]).item(),
                "add_to_prefill_rank": detail.rank_score(added, i),
                "remove_from_decode_drop": (sd[i] - reverted[i]).item(),
                "remove_from_decode_rank": detail.rank_score(reverted, i),
            }
            for i in sorted(watched)
        }
    return meta
