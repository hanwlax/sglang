"""Compare within-checkpoint changes in block updates on archived TP8 histories."""

import argparse
import json
from pathlib import Path

import activation_slices as slices
import gpqa_fixed_decode as decode
from gpqa_long_prefill import LENGTHS, digest, fixed, publish, run_path
from gpqa_route_detail import checked, pre_row, rms

STAGES = ("layer.input", "layer.output", "moe.branch_with_identity", "moe.route_ids")
EARLY_LAYERS = (1, 2)
RESIDUALS = ("moe.input.residual", "attn1.input.residual", "dense1.input.residual")
FIELDS = (
    "attention_backend",
    "kv_cache_dtype",
    "dtype",
    "chunked_prefill_size",
    "moe_ascend_ops_config",
    "enable_attn_tp_input_scattered",
    "disable_overlap_schedule",
)


def measure(pre, dec):
    def routes(row):
        ids = row["moe.route_ids"]
        if (
            ids.is_floating_point()
            or ids.shape != (12,)
            or len(set(ids.tolist())) != 12
            or ids.min() < 0
        ):
            raise ValueError("expected 12 distinct nonnegative expert IDs")
        return set(ids.tolist())

    p, d = routes(pre), routes(dec)
    for side in (pre, dec):
        for stage in STAGES[:-1]:
            x = checked(side[stage])
            if x.shape != (30,) or not x.is_floating_point():
                raise ValueError(f"{stage}: expected the first 30 hidden channels")
    delta = {k: dec[k].double() - pre[k].double() for k in STAGES[:-1]}
    incoming = delta["layer.input"]
    outgoing = delta["layer.output"]
    update = outgoing - incoming
    moe = delta["moe.branch_with_identity"]
    ref = rms(pre["layer.output"].double() - pre["layer.input"].double())
    return {
        "incoming_rms": rms(incoming),
        "outgoing_rms": rms(outgoing),
        "update_delta_rms": rms(update),
        "prefill_update_rms": ref,
        "update_relative_l2": rms(update) / ref if ref else None,
        "moe_delta_rms": rms(moe),
        "update_minus_moe_delta_rms": rms(update - moe),
        "removed": sorted(p - d),
        "added": sorted(d - p),
    }


def split_update(pre, dec):
    def increments(side):
        for key in RESIDUALS:
            x = checked(side[key])
            if x.shape != (30,) or not x.is_floating_point():
                raise ValueError(f"{key}: expected the first 30 hidden channels")
        after_attn0, after_dense0, after_attn1 = (side[k].double() for k in RESIDUALS)
        moe = side["moe.branch_with_identity"].double()
        return {
            "attn0": after_attn0 - side["layer.input"].double(),
            "dense0": after_dense0 - after_attn0,
            "attn1": after_attn1 - after_dense0,
            "dense1_and_merge": side["layer.output"].double() - after_attn1 - moe,
            "moe_with_identity": moe,
        }

    left, right = increments(pre), increments(dec)
    total = (dec["layer.output"].double() - dec["layer.input"].double()) - (
        pre["layer.output"].double() - pre["layer.input"].double()
    )
    energy = total.dot(total).item()
    parts = {}
    for name, ref in left.items():
        delta = right[name] - ref
        size, scale = rms(delta), rms(ref)
        parts[name] = {
            "delta_rms": size,
            "prefill_rms": scale,
            "relative_l2": size / scale if scale else None,
            "projection": delta.dot(total).item() / energy if energy else None,
        }
    return parts


def paired_capture(work, ids, label):
    n = len(ids)
    pre = run_path(work, label, n, ids)
    dec = Path((work / "fixed_decode" / f"{label}-{n}.path").read_text().strip())
    ranks, info, _ = decode.verify(dec, label, ids)
    pre_info = slices.read(pre / "server.json")
    slices.validate_service(pre_info, label, decode.TP)
    for k in ("model_path", *FIELDS):
        if pre_info.get(k) != info.get(k):
            raise ValueError(f"{label} prefill/decode deployment mismatch: {k}")
    return pre, dec, ranks, info


def load(work, ids, label, early_split=False):
    n = len(ids)
    pre, dec, ranks, info = paired_capture(work, ids, label)
    sha = digest(ids)
    rows = []
    for i in EARLY_LAYERS if early_split else range(decode.LAYERS):
        p, d = {}, {}
        for stage in STAGES + RESIDUALS if early_split else STAGES:
            key = f"L{i}_{stage}"
            p[stage] = pre_row(pre, key, n - 1, sha)
            d[stage] = ranks[0]["matrices"][key]
        row = measure(p, d)
        if early_split:
            row.update(layer=i, terms=split_update(p, d))
        rows.append(row)
    config = {k: info.get(k) for k in FIELDS}
    config.update(
        graph_bs=ranks[0]["graph_bs"], attention_variant=ranks[0]["attention_variant"]
    )
    return (
        rows,
        config,
        {"prefill": str(pre), "decode": str(dec), "model_path": info["model_path"]},
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument(
        "--early-split",
        action="store_true",
        help="Split block updates at L1 and L2 on the same sampled channels.",
    )
    args = cli.parse_args()
    work = args.work
    history = fixed(work)
    report = []
    for n in LENGTHS:
        ids = history[:n]
        ints, ic, ip = load(work, ids, "int8", args.early_split)
        fps, fc, fp = load(work, ids, "fp8", args.early_split)
        if ic != fc:
            raise ValueError(f"different INT8/FP8 deployments at {n}: {ic} vs {fc}")
        print(f"position={n - 1} input={ids[-1]} graph_bs={ic['graph_bs']} channels=30")
        if args.early_split:
            print("layer term INT8_rms FP8_rms INT8_rel FP8_rel INT8_proj FP8_proj")
            for a, b in zip(ints, fps, strict=True):
                for name, left in a["terms"].items():
                    right = b["terms"][name]
                    values = [
                        side[field]
                        for field in ("delta_rms", "relative_l2", "projection")
                        for side in (left, right)
                    ]
                    print(
                        f"L{a['layer']}",
                        name,
                        *("NA" if v is None else f"{v:.7f}" for v in values),
                    )
        else:
            print(
                "layer  INT8_update  FP8_update  INT8_moe  FP8_moe  route_swaps(INT8/FP8)"
            )
            for i, (a, b) in enumerate(zip(ints, fps, strict=True)):
                print(
                    f"L{i}  {a['update_delta_rms']:.7f}  {b['update_delta_rms']:.7f}  "
                    f"{a['moe_delta_rms']:.7f}  {b['moe_delta_rms']:.7f}  "
                    f"{len(a['added'])}/{len(b['added'])}"
                )
        report.append(
            {
                "position": n - 1,
                "input_id": ids[-1],
                "prefix_sha256": digest(ids),
                "config": ic,
                "captures": {"int8": ip, "fp8": fp},
                "int8": ints,
                "fp8": fps,
            }
        )
    filename = "early_block_terms.json" if args.early_split else "block_updates.json"
    target = work / "fixed_decode" / filename
    publish(target, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", target)


if __name__ == "__main__":
    main()
