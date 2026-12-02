"""Compare within-checkpoint changes in block updates on archived TP8 histories."""

import argparse
import json
from pathlib import Path

import activation_slices as slices
import gpqa_fixed_decode as decode
from gpqa_long_prefill import LENGTHS, digest, fixed, publish, run_path
from gpqa_route_detail import checked, pre_row, rms

STAGES = ("layer.input", "layer.output", "moe.branch_with_identity", "moe.route_ids")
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


def load(work, ids, label):
    n = len(ids)
    pre = run_path(work, label, n, ids)
    dec = Path((work / "fixed_decode" / f"{label}-{n}.path").read_text().strip())
    ranks, info, _ = decode.verify(dec, label, ids)
    pre_info = slices.read(pre / "server.json")
    slices.validate_service(pre_info, label, decode.TP)
    for k in ("model_path", *FIELDS):
        if pre_info.get(k) != info.get(k):
            raise ValueError(f"{label} prefill/decode deployment mismatch: {k}")
    sha = digest(ids)
    rows = []
    for i in range(decode.LAYERS):
        p, d = {}, {}
        for stage in STAGES:
            key = f"L{i}_{stage}"
            p[stage] = pre_row(pre, key, n - 1, sha)
            d[stage] = ranks[0]["matrices"][key]
        rows.append(measure(p, d))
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
    work = cli.parse_args().work
    history = fixed(work)
    report = []
    for n in LENGTHS:
        ids = history[:n]
        ints, ic, ip = load(work, ids, "int8")
        fps, fc, fp = load(work, ids, "fp8")
        if ic != fc:
            raise ValueError(f"different INT8/FP8 deployments at {n}: {ic} vs {fc}")
        print(f"position={n - 1} input={ids[-1]} graph_bs={ic['graph_bs']} channels=30")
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
    target = work / "fixed_decode" / "block_updates.json"
    publish(target, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", target)


if __name__ == "__main__":
    main()
