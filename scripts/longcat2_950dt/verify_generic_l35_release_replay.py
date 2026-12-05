"""Replay GPQA #71 on native FP8 with the local or published L35 dense0 up weight."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import save_file
from verify_38layer_stream import run_streaming_38layer
from verify_cpu_ref import SafetensorsReader
from verify_generic_int8_38l import read_baseline
from verify_generic_l35_branches import file_sha, load_sources, load_tensor, read_json
from verify_generic_l35_dense import digest
from verify_generic_l35_published_up import REFERENCE, prepare_public_up
from verify_generic_l36_swap import LastLayer
from verify_generic_o_proj_38l import MODULES, load_history, save
from verify_generic_prefix_blocks import focus_rows
from verify_generic_prefix_parallel import distribute, experiment_logs, launch_stage
from verify_generic_readout import PAIRS

INDEX = "model.safetensors.index.json"
ARMS = ("archived_fp8", "published_up")


def make_view(model, view, raw, ref):
    """Give the native reader an index with just the up tensor redirected."""
    index = read_json(model / INDEX)
    mapping = index["weight_map"]
    key = ref["tensor_key"]
    single = "published-l35-up.safetensors"
    if mapping[key] != ref["shard_name"] or single in mapping.values():
        raise ValueError("Unexpected FP8 shard map")
    view.mkdir()
    (view / "config.json").symlink_to(model / "config.json")
    for name in set(mapping.values()):
        if Path(name).name != name:
            raise ValueError(f"Unexpected shard name {name!r}")
        (view / name).symlink_to(model / name)
    weight = torch.frombuffer(bytearray(raw.read_bytes()), dtype=torch.float8_e4m3fn)
    weight = weight.reshape(ref["shape"])
    if digest(weight) != ref["tensor_sha256"]:
        raise ValueError("Published raw bytes changed before building the view")
    save_file({key: weight}, str(view / single))
    mapping[key] = single
    save(view, INDEX, index)


def prepare(report, run, source):
    release = read_json(report)
    ref = read_json(REFERENCE)
    groups = release["release_sources"]["weight_groups"]
    manifest = release["release_sources"]["manifest"]
    shards = read_json(Path(release["shards_report"]), release["shards_report_sha256"])
    operands = shards["verified_target_operands"]
    if (
        release["status"] != "mismatch"
        or groups["status"] != "mismatch"
        or groups["evidence_sha256"] != file_sha(REFERENCE)
        or groups["release_tensor_sha256"] != ref["tensor_sha256"]
        or groups["archived_tensor_sha256"] != operands["weight_sha256"]
        or groups["archived_tensor_sha256"] == ref["tensor_sha256"]
        or manifest["shards"][ref["shard_name"]]["release"]["sha256"]
        != ref["shard_sha256"]
    ):
        raise ValueError(
            "Release report does not identify this published/archived tensor pair"
        )

    branch_dir = next(
        (p for p in report.parents if p.name.startswith("l35_branches_")), None
    )
    if branch_dir is None:
        raise ValueError("Expected the release report inside the L35 branches run")
    branch = read_json(branch_dir / "meta.json")
    prefix = Path(branch["prefix_report"])
    identity, ids, marks, models, _, comp, _, _ = load_sources(prefix)
    if any(branch[k] != v for k, v in identity.items()):
        raise ValueError("L34 input metadata differs from the validated branch run")
    boundary = prefix.parent / "fp8_L34.pt"
    if file_sha(boundary) != branch["input_sha256"]:
        raise ValueError(f"Archived L34 residual changed: {boundary}")
    model = models["fp8"]
    if model != Path(shards["checkpoint"]["checkpoint"]).resolve():
        raise ValueError("Replay checkpoint differs from the audited checkpoint")
    for name in ("config.json", INDEX):
        item = manifest["checkpoint_files"][name]
        if (
            item["status"] != "match"
            or file_sha(model / name) != item["release_sha256"]
        ):
            raise ValueError(f"Checkpoint identity differs for {name}")
    rd = SafetensorsReader(model)
    scale = ref["tensor_key"] + "_scale_inv"
    if manifest["shards"][rd.weight_map[scale]]["status"] != "match":
        raise ValueError("The FP8 scale shard did not match the published reference")
    baseline_path = Path(comp["fp8_report"])
    baseline, _ = read_baseline(baseline_path, ids, marks)
    raw = prepare_public_up(run / "published_up.bin", source)
    make_view(model, run / "model", raw, ref)
    save(
        run,
        "meta.json",
        {
            "release_report": str(report),
            "release_report_sha256": file_sha(report),
            "reference_revision": ref["revision"],
            "tensor_key": ref["tensor_key"],
            "target_shape": ref["shape"],
            "weight_sha256": {
                "archived_fp8": operands["weight_sha256"],
                "published_up": ref["tensor_sha256"],
            },
            "scale_sha256": operands["scale_sha256"],
            "archived_model": str(model),
            "l34_boundary": str(boundary),
            "boundary_sha256": branch["input_sha256"],
            "history_sha256": identity["history_sha256"],
            "requant_block_fp8": identity["requant_block_fp8"],
            "baseline_device": baseline["device"],
            "positions": baseline["positions"],
            "fp8_baseline": str(baseline_path),
            "fp8_baseline_sha256": file_sha(baseline_path),
            "expert_chunk": comp["expert_chunk"],
        },
    )


@torch.no_grad()
def score_model(meta, model, expected_weight_sha, device_id, start_layer):
    ids, marks = load_history(Path(meta["positions"]))
    reader = SafetensorsReader(model)
    key = meta["tensor_key"]
    weight, scale = reader.get_raw(key), reader.get_raw(key + "_scale_inv")
    if (
        weight.dtype != torch.float8_e4m3fn
        or list(weight.shape) != meta["target_shape"]
        or digest(weight) != expected_weight_sha
        or digest(scale) != meta["scale_sha256"]
    ):
        raise ValueError(f"{model} native reader returned different operands")
    del reader, weight, scale
    setting = os.environ.setdefault(
        "SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8", meta["requant_block_fp8"]
    )
    if setting != meta["requant_block_fp8"]:
        raise ValueError("Requant setting differs from the archived run")
    import sgl_kernel_npu  # noqa: F401 - register CANN ops before initializing the NPU
    import torch_npu  # noqa: F401

    device = torch.device(f"npu:{device_id}")
    torch.npu.set_device(device)
    replay = LastLayer("fp8", ids, marks)
    replay.modules = MODULES[2 * start_layer :]
    hidden = None
    if start_layer == 35:
        hidden = load_tensor(Path(meta["l34_boundary"]))
        if hidden.dtype != torch.bfloat16 or hidden.shape != (len(ids), 8192):
            raise ValueError("Expected the full-sequence L34 BF16 residual")
    elif start_layer != 0:
        raise ValueError("Expected a full replay or a verified L34 boundary")
    status = run_streaming_38layer(
        model,
        device,
        torch.tensor(ids, dtype=torch.int32),
        start_layer,
        38,
        1,
        meta["expert_chunk"],
        None,
        initial_hidden=hidden,
        loop_replay=replay,
    )
    focus = focus_rows(replay.fixed, replay.scores, ids, replay.start)
    return {
        "device": device_id,
        "focus": focus,
        "scores": replay.scores,
        "cpu_reference_warn": bool(status),
        "modules": replay.executed,
    }


def score(run, arm, device_id):
    meta = read_json(run / "meta.json")
    model = Path(meta["archived_model"]) if arm == "archived_fp8" else run / "model"
    result = score_model(meta, model, meta["weight_sha256"][arm], device_id, 35)
    save(run, arm + ".json", {"arm": arm, **result})


def repeat_window(scores, onset):
    rows = [r for r in scores if r["target_position"] >= onset]
    if [r["target_position"] for r in rows] != list(range(onset, onset + 32)):
        raise ValueError("Expected 32 consecutive repeat-window rows")
    wins = [r["target_position"] for r in rows if r["gap"] > 0]
    return {
        "strict_top1": len(wins),
        "first_strict_top1": next(iter(wins), None),
        "ties": sum(r["gap"] == 0 for r in rows),
        "mean_gap": sum(r["gap"] for r in rows) / len(rows),
    }


def summarize(run):
    meta = read_json(run / "meta.json")
    baseline_path = Path(meta["fp8_baseline"])
    if file_sha(baseline_path) != meta["fp8_baseline_sha256"]:
        raise ValueError("FP8 baseline changed during replay")
    ids, marks = load_history(Path(meta["positions"]))
    _, archived = read_baseline(baseline_path, ids, marks)
    arms = {a: read_json(run / (a + ".json")) for a in ARMS}
    old, new = (arms[a] for a in ARMS)
    if old["scores"] != archived:
        raise ValueError(
            "Local-weight control failed to reproduce the 96 archived FP8 scores"
        )
    for pos, other in PAIRS.items():
        expected = archived[pos - marks["before"]["target_position"]]
        fixed = old["focus"][str(pos)]
        if (other, fixed["probe"], fixed["competitor"], fixed["gap"]) != (
            expected["competitor_id"],
            expected["probe_logit"],
            expected["competitor_logit"],
            expected["gap"],
        ):
            raise ValueError(f"Local-weight fixed-pair control failed at {pos}")
    print("VERIFIED archived_fp8 96 scores, 3 fixed pairs", flush=True)
    changes = {}
    for pos in PAIRS:
        a, b = (r["focus"][str(pos)] for r in (old, new))
        changes[str(pos)] = {
            ARMS[0]: a,
            ARMS[1]: b,
            "delta_fixed_gap": b["gap"] - a["gap"],
            "delta_gap_to_strongest": b["gap_to_strongest"] - a["gap_to_strongest"],
        }
        print("PUBLISHED_UP", pos, json.dumps(changes[str(pos)]), flush=True)
    window = {
        arm: repeat_window(result["scores"], marks["first_word"]["target_position"])
        for arm, result in arms.items()
    }
    print("REPEAT_WINDOW", json.dumps(window), flush=True)
    return {
        "meta": meta,
        "arms": arms,
        "focus_changes": changes,
        "repeat_window": window,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--release-report", type=Path)
    cli.add_argument(
        "--source-fp8",
        type=Path,
        help="Published shard, model directory or verified raw up bytes; default uses the pinned release URL",
    )
    cli.add_argument("--devices", nargs="+", type=int, default=[0, 1])
    cli.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    cli.add_argument("--run-dir", type=Path, help=argparse.SUPPRESS)
    cli.add_argument("--device", type=int, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.arm:
        if args.run_dir is None or args.device is None:
            cli.error("Internal worker requires --run-dir and --device")
        score(args.run_dir, args.arm, args.device)
        return
    if (
        not args.release_report
        or min(args.devices) < 0
        or len(set(args.devices)) != len(args.devices)
    ):
        cli.error("Supply --release-report and distinct nonnegative --devices")
    start = monotonic()
    report = args.release_report.resolve(strict=True)
    run = Path(tempfile.mkdtemp(prefix="l35_published_replay_", dir=report.parent))
    with experiment_logs(run) as (logs, lock):
        print("RUN", run, "DEVICES", args.devices, "LOGS", logs, flush=True)
        prepare(report, run, args.source_fp8)
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--run-dir",
            str(run),
        ]

        def launch(device, arm):
            launch_stage(cmd, arm, device, ["--arm", arm], logs, lock)

        # Run the intervention on the same logical device as a native control.
        # When its archived device is available the fresh control may run in parallel.
        baseline_device = read_json(run / "meta.json")["baseline_device"]
        if baseline_device in args.devices:
            devices = [
                baseline_device,
                *(d for d in args.devices if d != baseline_device),
            ]
        else:
            devices = args.devices[:1]
        jobs = ["published_up", "archived_fp8"] if len(devices) > 1 else ARMS
        distribute(devices, jobs, launch)
    result = summarize(run)
    result["elapsed_s"] = round(monotonic() - start, 1)
    save(run, "comparison.json", result)
    print(
        "REPORT", run / "comparison.json", "elapsed_s", result["elapsed_s"], flush=True
    )


if __name__ == "__main__":
    main()
