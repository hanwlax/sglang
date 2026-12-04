"""Trace the checkpoint keys and FFN channel correspondence for the GPQA 71 L35 up swap."""

import argparse
import itertools
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import torch
from checkpoint_paths import checkpoint_path
from verify_generic_l35_branches import file_sha, read_json
from verify_generic_l35_parallel import save_comparison
from verify_generic_l35_weight_catalog import WeightCatalog
from verify_generic_l35_weight_matching import match_channels
from verify_generic_l35_weight_swap_parallel import ARMS, FP8_UP, INT8_BASE, summarize

BASE = "model.layers.35.mlps.0"
PROJECTORS = ("gate_proj", "up_proj", "down_proj")
TARGET = BASE + ".up_proj"
PREFIXES = tuple(
    f"model.layers.{layer}.mlps.{mlp}.{part}"
    for layer in range(33, 38)
    for mlp in range(2)
    for part in PROJECTORS
)


def swap_inputs(path):
    digest = file_sha(path)
    swap = read_json(path, digest)
    meta = read_json(path.parent / "meta.json", swap["prepared_sha256"])
    if (
        meta != swap["meta"]
        or meta["protocol"] != "L35_up_full_history_signed_weight_term_v1"
    ):
        raise ValueError(
            "Expected the completed signed all-history L35 weight intervention"
        )
    audit = read_json(Path(meta["audit_report"]), meta["audit_sha256"])
    if (
        audit["gate_up_report_sha256"] != meta["gate_sha256"]
        or audit["gate_up_report"] != meta["gate_up_report"]
    ):
        raise ValueError("Swap and operand audit point to different gate/up controls")
    gate = read_json(Path(meta["gate_up_report"]), meta["gate_sha256"])
    cases = swap["cases"]
    for arm in (INT8_BASE, FP8_UP):
        if cases[arm] != gate["cases"][arm]:
            raise ValueError(f"Changed native endpoint {arm}")
    for arm, stages in ARMS.items():
        row = read_json(path.parent / f"arm_{arm}.json")
        if (
            row["prepared_sha256"] != swap["prepared_sha256"]
            or row["arm"] != arm
            or tuple(row["stages"]) != stages
            or row["focus"] != cases[arm]
        ):
            raise ValueError(f"Changed weight intervention {arm}")
    if (
        summarize(cases, audit["prior_final_logit_effect_of_fp8_up_with_int8_gate"])
        != swap["effects"]
    ):
        raise ValueError("Final logit contrasts disagree with archived endpoints")
    if any(
        row["input_sha256"] != meta["input_sha256"]
        or row["norm_output_sha256"] != meta["norm_output_sha256"]
        for row in audit["formats"].values()
    ):
        raise ValueError(
            "Input provenance disagrees between the swap and the native audit"
        )
    return digest, audit["formats"], meta["weight_term"]["weight_statistics"]


def vector_metrics(left, right):
    a, b = left.double().flatten(), right.double().flatten()
    na, nb = a.norm().item(), b.norm().item()
    return {
        "cosine": ((a @ b) / (na * nb)).clamp(-1, 1).item() if na and nb else None,
        "relative_l2_to_right": (a - b).norm().item() / nb if nb else None,
    }


def sample_catalog(catalog, shape, rows, cols):
    samples, metadata = {}, {}
    for name in PREFIXES:
        if not catalog.has(name):
            metadata[name] = {"available": False}
            continue
        matrix = catalog.matrix(name)
        metadata[name] = matrix.metadata
        if tuple(matrix.shape) == tuple(shape):
            samples[name] = matrix.sample(rows, cols)
        del matrix
    return samples, metadata


def nearest(target, candidates, split):
    # Choose by discovery coordinates. Report the independent columns for the same key.
    scores = []
    for name, candidate in candidates.items():
        fit = vector_metrics(target[:, :split], candidate[:, :split])
        if fit["cosine"] is not None:
            scores.append((abs(fit["cosine"]), name, fit["cosine"]))
    return [
        {
            "prefix": name,
            "fit_cosine": fit_cos,
            **vector_metrics(target[:, split:], candidates[name][:, split:]),
        }
        for _, name, fit_cos in sorted(scores, reverse=True)[:5]
    ]


@torch.inference_mode()
def analyze_catalogs(catalogs, *, seed=71):
    shape = catalogs["fp8"].matrix(TARGET).shape
    generator = torch.Generator().manual_seed(seed)
    rows = torch.randperm(shape[0], generator=generator)[:192].sort().values
    cols = torch.randperm(shape[1], generator=generator)[:256]
    split = len(cols) // 2
    if split == 0:
        raise ValueError("At least two distinct hidden coordinates are required")
    with ThreadPoolExecutor(max_workers=len(catalogs)) as pool:
        jobs = {
            fmt: pool.submit(sample_catalog, cat, shape, rows, cols)
            for fmt, cat in catalogs.items()
        }
        samples = {fmt: job.result() for fmt, job in jobs.items()}
    triples = {
        fmt: {p: cat.matrix(f"{BASE}.{p}") for p in PROJECTORS}
        for fmt, cat in catalogs.items()
    }
    coordinates, matching = {}, {}
    for left, right in itertools.combinations(catalogs, 2):
        a, b = samples[left][0], samples[right][0]
        if TARGET not in a or TARGET not in b:
            raise ValueError(f"{left}/{right}: missing or incompatible {TARGET}")
        pair = f"{left}_vs_{right}"
        coordinates[pair] = {
            "same_name": {
                name: vector_metrics(a[name], b[name])
                for name in PREFIXES
                if name in a and name in b
            },
            "left_up_best_on_right": nearest(a[TARGET], b, split),
            "right_up_best_on_left": nearest(b[TARGET], a, split),
        }
        matching[pair] = match_channels(triples[left], triples[right], seed=seed)
    return {
        "coordinate_sample": {
            "rows": rows.tolist(),
            "fit_columns": cols[:split].tolist(),
            "holdout_columns": cols[split:].tolist(),
        },
        "catalog": {
            fmt: {"checkpoint": cat.metadata, "matrices": samples[fmt][1]}
            for fmt, cat in catalogs.items()
        },
        "same_coordinates": coordinates,
        "channel_matching": matching,
    }


def run_experiment(args):
    start = monotonic()
    report = args.swap_report.resolve(strict=True)
    swap_sha, audited, statistics = swap_inputs(report)
    catalogs = {}
    verified = {}
    torch.set_num_threads(args.cpu_threads)
    for fmt in ("fp8", "int8"):
        row = audited[fmt]
        cat = WeightCatalog(checkpoint_path(row["model"]).resolve(strict=True), fmt)
        projection = cat.matrix(TARGET, expected=row["checkpoint_up_proj"])
        verified[fmt] = projection.metadata["verified_archive"]
        del projection
        catalogs[fmt] = cat
    if args.bf16_reference:
        catalogs["bf16"] = WeightCatalog(
            args.bf16_reference.resolve(strict=True), "bf16"
        )
    run = Path(tempfile.mkdtemp(prefix="l35_weight_layout_", dir=report.parent))
    print(
        "RUN",
        run,
        "CPU_THREADS",
        args.cpu_threads,
        "CHECKPOINTS",
        list(catalogs),
        flush=True,
    )
    analysis = analyze_catalogs(catalogs)
    if file_sha(report) != swap_sha:
        raise ValueError("Weight swap report changed while scanning checkpoints")
    elapsed = round(monotonic() - start, 1)
    out = save_comparison(
        run,
        {
            "swap_report": str(report),
            "swap_sha256": swap_sha,
            "archived_full_weight_statistics": statistics,
            "verified_target_operands": verified,
            **analysis,
            "elapsed_s": elapsed,
        },
    )
    for pair, comparison in analysis["same_coordinates"].items():
        print("NAMED_UP", pair, json.dumps(comparison["same_name"][TARGET]))
        neighbors = {
            key.removeprefix("model.layers."): metrics["cosine"]
            for key, metrics in comparison["same_name"].items()
            if key.split(".")[2] in {"34", "35", "36"} and ".mlps.0." in key
        }
        print("NEIGHBOR_CONTROLS", pair, json.dumps(neighbors))
        for direction in ("left_up_best_on_right", "right_up_best_on_left"):
            print("NEARBY", pair, direction, json.dumps(comparison[direction][:3]))
        print(
            "CHANNELS", pair, json.dumps(analysis["channel_matching"][pair]["summary"])
        )
    print("REPORT", out, "elapsed_s", elapsed, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--swap-report",
        required=True,
        type=Path,
        help="Completed l35_weight_swap comparison.json",
    )
    cli.add_argument(
        "--bf16-reference",
        type=Path,
        help="Separate upstream BF16 safetensors checkpoint, when available",
    )
    cli.add_argument(
        "--cpu-threads",
        type=int,
        default=4,
        help="CPU intra-op threads, with independent checkpoint reads in parallel",
    )
    args = cli.parse_args()
    if args.cpu_threads < 1:
        cli.error("--cpu-threads must be positive")
    run_experiment(args)


if __name__ == "__main__":
    main()
