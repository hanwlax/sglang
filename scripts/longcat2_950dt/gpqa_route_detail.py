"""Capture and attribute the natural FP8 routes of the last fixed GPQA token."""

import argparse
import json
import uuid
from pathlib import Path
from urllib.request import urlopen

import activation_slices as slices
import gpqa_fixed_decode as decode
import torch
from gpqa_long_prefill import digest, fixed, publish


def checked(x):
    if not torch.isfinite(x.double()).all():
        raise ValueError("nonfinite diagnostic operand")
    return x


def rms(x):
    return checked(x).double().square().mean().sqrt().item()


def pre_row(path, key, position, sha):
    hits = []
    for f in sorted((path / "full").glob(f"full_{key}_TP*.pt")):
        d = torch.load(f, map_location="cpu", weights_only=True)
        if d["identity"]["input_hash"] != sha or d["mode"] != "EXTEND":
            raise ValueError(f"wrong prefill provenance: {f}")
        if position in d["rows"]:
            hits.append(d["tensor"][d["rows"].index(position)])
    if not hits or any(not torch.equal(hits[0], v) for v in hits[1:]):
        raise ValueError(f"missing or inconsistent prefill row for {key}")
    return checked(hits[0])


def cutoff(scores, ids):
    scores = checked(scores).double()
    if (
        scores.shape != (896,)
        or len(set(ids)) != 12
        or not all(0 <= i < 896 for i in ids)
    ):
        raise ValueError("expected 896 scores and 12 distinct global IDs")
    ordered = scores.sort(descending=True).values
    selected = torch.zeros(896, dtype=torch.bool)
    selected[ids] = True
    return {
        "topk_valid": bool(scores[selected].min() >= scores[~selected].max()),
        "score12": ordered[11].item(),
        "score13": ordered[12].item(),
        "margin": (ordered[11] - ordered[12]).item(),
    }


def rank_score(scores, i):
    return {
        "score": scores[i].item(),
        "rank_min": 1 + int((scores > scores[i]).sum()),
        "rank_max": int((scores >= scores[i]).sum()),
    }


def route(get, layer):
    ids = get(f"L{layer}_moe.route_ids").tolist()
    weights = checked(get(f"L{layer}_moe.route_weights")).double()
    scores = get(f"L{layer}_moe.selection_scores")
    return scores, dict(zip(ids, weights.tolist(), strict=True)), cutoff(scores, ids)


def mc2_rows(ranks, selected, source):
    """Match within the counted local expert segment, never by a wire slot guess."""
    mc = {r["mc2"]["ep"]: r["mc2"] for r in ranks}
    src = ranks[0]["mc2"]
    if set(mc) != set(range(8)) or any(
        (m["ffn"], m["copies"]) != (768, 128) for m in mc.values()
    ):
        raise ValueError("expected EP8, 768 contiguous FFNs and 128 copy experts")
    if (
        set(src["ids"][0].tolist()) != set(selected)
        or not torch.equal(src["input"][0, :30], source)
        or (src["mask"] is not None and not bool(src["mask"].reshape(-1)[0]))
    ):
        raise ValueError("MC2 source row differs from the verified decode row")
    sig = checked(src["input"][0]).float()
    # Independently count active source slots across the EP group. This
    # checks the count convention and contiguous global-to-local expert map.
    active_ids = []
    for m in mc.values():
        routes = m["ids"]
        if m["mask"] is not None:
            routes = routes[m["mask"].reshape(-1).bool()]
        active_ids.append(routes.reshape(-1).long())
    active = torch.cat(active_ids)
    expected = torch.bincount(active[(active >= 0) & (active < 768)], minlength=768)
    result = {}
    for i in sorted(k for k in selected if k < 768):
        owner, local = divmod(i, 96)
        m = mc[owner]
        counts = m["counts"].reshape(-1).long()
        if (
            counts.numel() != 96
            or counts.min() < 0
            or counts.sum() > min(len(m["expanded"]), len(m["w2"]))
        ):
            raise ValueError(f"EP{owner}: invalid expert group counts")
        if not torch.equal(counts, expected[owner * 96 : (owner + 1) * 96]):
            raise ValueError(
                f"EP{owner}: MC2 counts disagree with active global source routes"
            )
        lo = int(counts[:local].sum())
        hi = lo + int(counts[local])
        x = m["expanded"][lo:hi]
        values = checked(x.float())
        if x.dtype == src["input"].dtype:
            matches = (values == sig).all(dim=1)
        elif x.dtype in (torch.int8, torch.float8_e4m3fn):
            # Dynamic symmetric quantization retains the sign of nonzero codes.
            matches = ((values == 0) | (values.sign() == sig.sign())).all(dim=1)
        else:
            raise ValueError(f"unsupported MC2 wire dtype {x.dtype}")
        v = checked(m["w2"][lo:hi][matches]).double()
        if not len(v) or not torch.equal(v, v[:1].expand_as(v)):
            raise ValueError(
                f"expert {i}: {len(v)}/{hi - lo} matching rows without a unique W2 vector"
            )
        result[i] = v[0]
    return result


def contributions(get, weights, w2):
    source = get("L4_moe.input").double()
    return {i: w * (source if i >= 768 else w2[i]) for i, w in weights.items()}


def decompose(p, d, pre_branch, dec_branch):
    z = torch.zeros_like(pre_branch, dtype=torch.float64)
    groups = {
        name: z.clone()
        for name in ("identity", "added_ffn", "removed_ffn", "common_ffn")
    }
    experts = {}
    for i in sorted(p.keys() | d.keys()):
        diff = d.get(i, z) - p.get(i, z)
        if i >= 768:
            group = "identity"
        elif i not in p:
            group = "added_ffn"
        elif i not in d:
            group = "removed_ffn"
        else:
            group = "common_ffn"
        groups[group] += diff
        experts[i] = {"group": group, "delta_rms": rms(diff), "delta": diff.tolist()}
    actual = dec_branch.double() - pre_branch.double()
    residual = actual - sum(groups.values(), z)
    base = rms(pre_branch)
    diff = rms(actual)
    return {
        "prefill_branch_rms": base,
        "branch_delta_rms": diff,
        "branch_relative_l2": diff / base if base else None,
        "prefill_closure_rms": rms(pre_branch - sum(p.values(), z)),
        "decode_closure_rms": rms(dec_branch - sum(d.values(), z)),
        "delta_closure_rms": rms(residual),
        "closure_over_delta": rms(residual) / diff if diff else None,
        "group_rms": {k: rms(v) for k, v in groups.items()},
        "experts": experts,
    }


def load_pair(work, run):
    ids = fixed(work)
    sha = digest(ids)
    pre = Path((run / "prefill.path").read_text().strip())
    dec = Path((run / f"fp8-{len(ids)}.path").read_text().strip())
    if slices.read(pre / "request.json")["input_ids"] != ids:
        raise ValueError("prefill history changed")
    ranks, info, emitted = decode.verify(dec, "fp8", ids)
    if slices.read(pre / "server.json")["model_path"] != info["model_path"]:
        raise ValueError("prefill and decode have different weights")

    return ids, sha, pre, dec, ranks, emitted


def report(work, run):
    ids, sha, pre, dec, ranks, emitted = load_pair(work, run)
    position = len(ids) - 1

    def pv(key):
        return pre_row(pre, key, position, sha)

    dv = ranks[0]["matrices"].__getitem__
    out = {
        "prefix_sha256": sha,
        "position": position,
        "token": ids[-1],
        "next_token": emitted[1],
        "prefill": str(pre),
        "decode": str(dec),
        "routes": {},
    }
    for layer in (3, 4):
        ps, pw, pc = route(pv, layer)
        ds, dw, dc = route(dv, layer)
        swaps = pw.keys() ^ dw.keys()
        entry = {
            "prefill": pc,
            "decode": dc,
            "removed": sorted(pw.keys() - dw.keys()),
            "added": sorted(dw.keys() - pw.keys()),
            "candidates": {
                i: {
                    "prefill": rank_score(ps, i),
                    "decode": rank_score(ds, i),
                    "prefill_weight": pw.get(i),
                    "decode_weight": dw.get(i),
                }
                for i in sorted(swaps)
            },
        }
        out["routes"][layer] = entry
        print("ROUTE", layer, json.dumps(entry))
    # pw/dw above refer to block 4.
    target = run / "route_detail.json"
    try:
        pre_w2 = {i: pv(f"L4_moe.expert{i}.w2").double() for i in pw if i < 768}
        dec_w2 = mc2_rows(ranks, dw, dv("L4_moe.input"))
        attrib = decompose(
            contributions(pv, pw, pre_w2),
            contributions(dv, dw, dec_w2),
            pv("L4_moe.branch_with_identity"),
            dv("L4_moe.branch_with_identity"),
        )
        out["L4"] = attrib
        print("L4", json.dumps({k: v for k, v in attrib.items() if k != "experts"}))
        for i, e in sorted(attrib["experts"].items(), key=lambda x: -x[1]["delta_rms"]):
            print("EXPERT", i, e["group"], f"delta_rms={e['delta_rms']:.8g}")
    except (KeyError, ValueError) as exc:
        out["attribution_error"] = str(exc)
        raise
    finally:
        target.write_text(json.dumps(out, indent=2, allow_nan=False))
        print("REPORT", target)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("capture", "report"))
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--run", type=Path, help="existing pair to analyze offline")
    cli.add_argument("--url", default="http://127.0.0.1:10086")
    cli.add_argument("--timeout", type=int, default=3600)
    args = cli.parse_args()
    if args.command == "report":
        if not args.run:
            cli.error("report needs --run")
        return report(args.work, args.run)
    if args.run:
        cli.error("--run is only for report; capture always collects fresh data")
    ids = fixed(args.work)
    if (len(ids), ids[-1]) != (4096, 444):
        raise ValueError(
            "expected the fixed generic prefix ending at position 4095, token 444"
        )
    with urlopen(args.url.rstrip("/") + "/server_info", timeout=30) as resp:
        decode.service(json.load(resp), "fp8")
    run = args.work / ("route_detail_" + uuid.uuid4().hex[:12])
    run.mkdir()
    print("RUN", run, flush=True)
    args.label, args.tp, args.tokens, args.ids = (
        "fp8",
        8,
        len(ids),
        args.work / "prefix.json",
    )
    pre = slices.capture(args)
    publish(run / "prefill.path", str(pre) + "\n")
    pre_row(pre, "L3_moe.selection_scores", len(ids) - 1, digest(ids))
    decode.capture(args, ids, run, lengths=(len(ids),))
    report(args.work, run)


if __name__ == "__main__":
    main()
