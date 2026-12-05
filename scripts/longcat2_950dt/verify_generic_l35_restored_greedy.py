"""Test four greedy decisions from GPQA #71 position 9507 with release shard 108."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import monotonic

import torch
from audit_longcat_fp8_shards import MANIFEST, identity
from checkpoint_checksums import read_sha256sums
from generic_l35_stream_worker import (
    LastRow,
    archive_comparison,
    boundary_identity,
    read_boundary,
    tensor_sha,
    validate_saved,
)
from verify_generic_l35_branches import file_sha, read_json
from verify_generic_l35_free_decode import run_stats
from verify_generic_l35_local_decode import pair_results, read_arms
from verify_generic_l35_published_up import REFERENCE
from verify_generic_l35_restored_shard import INDEX, current_version
from verify_generic_o_proj_38l import HISTORY_SHA, digest, load_history, save
from verify_generic_prefix_parallel import distribute, experiment_logs
from verify_generic_prefix_parallel import launch_live_stage as launch_stage

START, LIMIT = 9507, 4
ARM = "restored_108"


def score_rows(arm, history):
    rows = arm["scores"]
    if len(rows) != 96 or any(
        (row["target_position"], row["target_id"], row["logit_row"])
        != (pos, history[pos], pos - 1)
        for pos, row in enumerate(rows, 9442)
    ):
        raise ValueError("Fixed-history rows differ from the archived tokens")
    return {row["target_position"]: row for row in rows}


def prepare(report_path, source):
    restored = read_json(report_path)
    meta = restored["meta"]
    ref = read_json(REFERENCE)
    prior_path = Path(meta["prior_report"])
    prior = read_json(prior_path, meta["prior_sha256"])
    diff = read_json(Path(meta["diff_report"]), meta["diff_sha256"])
    model = Path(meta["model_dirs"][ARM])
    shard = model / meta["shard_name"]
    if (
        not shard.samefile(diff["release"]["path"])
        or meta["shard_name"] != ref["shard_name"]
        or meta["shard_sha256"][ARM] != ref["shard_sha256"]
        or meta["reference_revision"] != ref["revision"]
        or meta["history_sha256"] != HISTORY_SHA
        or meta["weight_sha256"]["published_up"] != ref["tensor_sha256"]
        or any(prior["meta"][k] != v for k, v in meta.items() if k in prior["meta"])
        or restored["arms"]["up_only"]["scores"]
        != prior["arms"]["published_up"]["scores"]
    ):
        raise ValueError(
            "Shard, model, history or up-only control differs from the restored replay"
        )
    version = current_version(diff["release"], ref["shard_sha256"])
    expected, _ = read_sha256sums(MANIFEST)
    config = read_json(model / "config.json", expected["config.json"])
    index = read_json(model / INDEX, expected[INDEX])["weight_map"]
    if index.get(ref["tensor_key"]) != shard.name:
        raise ValueError("Weight index points outside verified release shard")
    gen_path = model / "generation_config.json"
    eos = read_json(gen_path).get("eos_token_id") if gen_path.exists() else None
    eos = config["eos_token_id"] if eos is None else eos
    eos = [eos] if type(eos) is int else eos
    if not eos or any(
        type(i) is not int or not 0 <= i < config["vocab_size"] for i in eos
    ):
        raise ValueError("Invalid EOS token configuration")
    ids, _ = load_history(Path(meta["positions"]))
    source = (source or prior_path.parent / "local_greedy_4").resolve(strict=True)
    old = read_arms(source, START)
    summary = pair_results(START, old, LIMIT, meta["prior_sha256"])
    baseline_report = source / f"local_greedy_{START}_comparison.json"
    if baseline_report.exists():
        paired = read_json(baseline_report)
        if (
            paired["replay_sha256"] != meta["prior_sha256"]
            or paired["pairs"][str(START)] != summary
        ):
            raise ValueError(
                "Saved greedy comparison disagrees with the per-arm results"
            )
    for arm, result in old.items():
        p = result["protocol"]
        expected_model = (
            Path(prior["meta"]["archived_model"])
            if arm == "archived_fp8"
            else prior_path.parent / "model"
        )
        if (
            Path(p["model"]) != expected_model
            or p["version"] != "single_node_full_prefix_greedy_v1"
            or p["history_sha256"] != HISTORY_SHA
            or p["prefix_sha256"] != digest(ids[:START])
            or p["expert_chunk"] != meta["expert_chunk"]
            or p["requant_block_fp8"] != meta["requant_block_fp8"]
            or p["eos_token_ids"] != sorted(set(eos))
        ):
            raise ValueError(f"Greedy settings differ from the restored run: {arm}")
        validate_saved(result, ids, score_rows(prior["arms"][arm], ids), eos)
    context = {
        "restored_report": str(report_path),
        "restored_sha256": file_sha(report_path),
        "baseline_dir": str(source),
        "baseline_sha256": {a: file_sha(source / f"{a}_{START}.json") for a in old},
        "model": str(model),
        "shard": str(shard),
        "shard_version": version,
        "shard_sha256": ref["shard_sha256"],
        "expert_chunk": meta["expert_chunk"],
        "requant_block_fp8": meta["requant_block_fp8"],
        "eos_token_ids": sorted(set(eos)),
        "positions": meta["positions"],
        "prefix_sha256": digest(ids[:START]),
    }
    # A reused, unpadded L34 state is valid only on the identical first history
    # and when every extra shard change is downstream of that boundary.
    late_only = diff["changed_tensors"] and all(
        k.startswith(("model.layers.35.", "model.layers.36.", "model.layers.37."))
        for k in diff["changed_tensors"]
    )
    common = boundary_identity(meta, meta["prior_sha256"], ids[:START])
    dirs = [source]
    shorter = old["published_up"].get("extended_from")
    if shorter:
        dirs.append(Path(shorter["path"]).parent)
    if late_only:
        for run_dir in dirs:
            cache = run_dir / ("L34_" + digest(common)) / "boundary.pt"
            if cache.is_file():
                context["initial_boundary"] = {"path": str(cache), "identity": common}
                break
    return context, ids, score_rows(restored["arms"][ARM], ids), summary


def result_path(run, prefix):
    return run / f"position_{len(prefix)}_{digest(prefix)}.json"


def verify_resume_inputs(saved, current, ids, *, announce=False):
    """Check a fresh preflight against the immutable identity of existing artifacts."""
    changed = sorted(
        k
        for k in saved.keys() | current.keys()
        if k not in saved or k not in current or saved[k] != current[k]
    )
    if not changed:
        return
    # prepare() has already verified the file contents at each current path.
    # Retain the original metadata and its digest even if a verified file moved.
    allowed = set()
    for path, fingerprint in (
        ("restored_report", "restored_sha256"),
        ("baseline_dir", "baseline_sha256"),
        ("positions", "prefix_sha256"),
        ("shard", "shard_sha256"),
    ):
        if (
            path in saved
            and path in current
            and saved.get(fingerprint) == current[fingerprint]
        ):
            allowed.add(path)
    if "model" in changed and saved.get("model"):
        # Equal shard 108 bytes alone cannot vouch for the rest of the checkpoint.
        try:
            if Path(saved["model"]).samefile(current["model"]):
                allowed.add("model")
        except OSError:
            pass
    if "shard_version" in changed:
        old_version = saved.get("shard_version")
        if (
            isinstance(old_version, list)
            and len(old_version) == 5
            and old_version[2] == current["shard_version"][2]
            and saved.get("shard_sha256") == current["shard_sha256"]
        ):
            allowed.add("shard_version")
    if "initial_boundary" in changed:
        meta = read_json(Path(current["restored_report"]), current["restored_sha256"])[
            "meta"
        ]
        expected = boundary_identity(meta, meta["prior_sha256"], ids[:START])
        if all(
            "initial_boundary" not in c
            or c["initial_boundary"].get("identity") == expected
            for c in (saved, current)
        ):
            allowed.add("initial_boundary")
    conflicts = [k for k in changed if k not in allowed]
    if conflicts:
        details = {
            k: {
                "saved": saved.get(k, "<missing>"),
                "current": current.get(k, "<missing>"),
            }
            for k in conflicts
        }
        raise ValueError(
            f"RESUME_MISMATCH {json.dumps(details)}. "
            "Use the original inputs in this run directory or select a new --run-dir."
        )
    if announce:
        print(
            "RESUME_VERIFIED", "runtime fields changed:", ", ".join(changed), flush=True
        )


def check_shard(meta):
    if list(identity(Path(meta["shard"]).stat())) != meta["shard_version"]:
        raise ValueError("Verified release shard changed during the run")


def save_layer_checkpoint(path, boundary, layer, hidden, warned):
    # L37 is scored immediately. Keep the L36 checkpoint until the score is saved.
    if layer == 37:
        return
    if (
        not 0 <= layer <= 36
        or hidden.shape != (boundary["length"], 8192)
        or hidden.dtype != torch.bfloat16
    ):
        raise ValueError(f"Invalid output residual for checkpoint L{layer}")
    cpu = hidden.detach().cpu().contiguous()
    header = {
        "identity": boundary,
        "layer": layer,
        "cpu_reference_warn": bool(warned),
        "hidden_sha256": tensor_sha(cpu),
    }
    # One worker per exact prefix under the coordinator lock. A later writer
    # can truncate an incomplete temp file left by SIGKILL.
    tmp = path.with_suffix(".pt.tmp")
    with tmp.open("wb") as stream:
        torch.save(
            {"header": header, "header_sha256": digest(header), "hidden": cpu}, stream
        )
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    print(f"CHECKPOINT L{layer:02d} position={boundary['length']} {path}", flush=True)


def load_layer_checkpoint(path, boundary):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    header, hidden = saved["header"], saved["hidden"]
    layer = header["layer"]
    if (
        header["identity"] != boundary
        or digest(header) != saved["header_sha256"]
        or type(layer) is not int
        or not 0 <= layer <= 36
        or type(header["cpu_reference_warn"]) is not bool
        or hidden.shape != (boundary["length"], 8192)
        or hidden.dtype != torch.bfloat16
        or tensor_sha(hidden) != header["hidden_sha256"]
    ):
        raise ValueError(
            f"Layer checkpoint failed identity or tensor verification: {path}"
        )
    print(
        f"RESUME L{layer:02d} -> L{layer + 1:02d} position={boundary['length']}",
        flush=True,
    )
    return hidden, header["cpu_reference_warn"], layer + 1


@torch.inference_mode()
def worker(run, suffix, device, runtime_context=None):
    saved = read_json(run / "meta.json")
    context = read_json(runtime_context) if runtime_context else saved
    ids, _ = load_history(Path(context["positions"]))
    verify_resume_inputs(saved, context, ids)
    cache_digest = digest(saved)
    prefix = ids[:START] + suffix
    if len(suffix) >= LIMIT or digest(ids[:START]) != context["prefix_sha256"]:
        raise ValueError("Unexpected worker prefix")
    check_shard(context)
    env = "SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8"
    if (
        os.environ.setdefault(env, context["requant_block_fp8"])
        != context["requant_block_fp8"]
    ):
        raise ValueError("FP8 requant setting differs from the archived run")
    import sgl_kernel_npu  # noqa: F401 - register ops before NPU initialization
    import torch_npu  # noqa: F401
    from verify_38layer_stream import run_streaming_38layer

    npu = torch.device(f"npu:{device}")
    torch.npu.set_device(npu)
    reset_peak = getattr(torch.npu, "reset_peak_memory_stats", None)
    if reset_peak is not None:
        reset_peak(npu)
    started = monotonic()
    score_path = result_path(run, prefix)
    checkpoint = score_path.with_suffix(".pt")
    checkpoint_id = {
        "format": "restored_fp8_layer_output_v1",
        "context_sha256": cache_digest,
        "prefix_sha256": digest(prefix),
        "length": len(prefix),
    }
    hidden, prefix_warn, first_layer = None, False, 0
    if checkpoint.is_file():
        hidden, prefix_warn, first_layer = load_layer_checkpoint(
            checkpoint, checkpoint_id
        )
    elif not suffix and "initial_boundary" in context:
        initial = context["initial_boundary"]
        if initial["identity"]["input_sha256"] != checkpoint_id["prefix_sha256"]:
            raise ValueError("Initial L34 cache belongs to a different prefix")
        hidden, prefix_warn = read_boundary(Path(initial["path"]), initial["identity"])
        first_layer = 35
    scorer = LastRow(len(prefix), first_layer)

    def checkpoint_layer(layer, residual, warned):
        check_shard(context)
        if scorer.executed != scorer.modules[: 2 * (layer + 1 - first_layer)]:
            raise ValueError(
                f"Could not verify both native FP8 projections through L{layer}"
            )
        save_layer_checkpoint(
            checkpoint, checkpoint_id, layer, residual, prefix_warn or warned
        )

    warn = run_streaming_38layer(
        Path(context["model"]),
        npu,
        torch.tensor(prefix, dtype=torch.int32),
        first_layer,
        38,
        1,
        context["expert_chunk"],
        None,
        loop_replay=scorer,
        initial_hidden=hidden,
        checkpoint_fp8_layer=checkpoint_layer,
    )
    if scorer.row is None:
        raise ValueError("No LM-head readout")
    check_shard(context)
    row = {
        **scorer.row,
        "target_position": len(prefix),
        "prefix_sha256": digest(prefix),
        "context_sha256": cache_digest,
        "device": device,
        "cpu_reference_warn": bool(warn or prefix_warn),
        "first_layer": first_layer,
        "elapsed_s": round(monotonic() - started, 1),
    }
    for label, api in (
        ("allocated", "max_memory_allocated"),
        ("reserved", "max_memory_reserved"),
    ):
        measure = getattr(torch.npu, api, None)
        if measure is not None:
            row[f"npu_allocator_peak_{label}_gib"] = round(measure(npu) / 2**30, 3)
    save(run, score_path.name, row)
    checkpoint.unlink(missing_ok=True)


def greedy_chain(candidate, eos, width, score_batch, read_score):
    """Only accept a result whose entire input follows the verified greedy history."""
    output, steps = [], []
    while len(output) < LIMIT and (not output or output[-1] not in eos):
        batch = [output.copy()]
        if output == candidate[: len(output)]:
            stop = min(LIMIT, len(candidate), len(output) + width)
            batch.extend(candidate[:i] for i in range(len(output) + 1, stop))
        score_batch(batch)
        for suffix in batch:
            if suffix != output:
                break
            row = read_score(suffix)
            output.append(row["token_id"])
            steps.append(row)
            if output[-1] in eos:
                break
    return output, steps


def run(args):
    started = monotonic()
    report = args.restored_report.resolve(strict=True) if args.restored_report else None
    directory = (args.run_dir or report.parent / "restored_greedy_4").resolve()
    metadata = directory / "meta.json"
    if not report and not metadata.is_file():
        raise ValueError(
            f"No saved run at {metadata}; supply --restored-report to start a new run"
        )
    directory.mkdir(parents=True, exist_ok=True)
    with experiment_logs(directory) as (logs, lock):
        saved = read_json(metadata) if metadata.exists() else None
        report = report or Path(saved["restored_report"]).resolve(strict=True)
        source = args.source_dir or (Path(saved["baseline_dir"]) if saved else None)
        print("PREFLIGHT", directory, "REPORT", report, flush=True)
        context, ids, fixed, baseline = prepare(report, source)
        eos = context["eos_token_ids"]
        if saved is None:
            saved = context
            save(directory, metadata.name, saved)
        verify_resume_inputs(saved, context, ids, announce=True)
        cache_digest = digest(saved)
        print("RUN", directory, "DEVICES", args.devices, "LOGS", logs, flush=True)
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--run-dir",
            str(directory),
        ]
        if saved != context:
            save(logs, "worker_context.json", context)
            cmd.extend(["--runtime-context", str(logs / "worker_context.json")])

        def read_score(suffix):
            prefix = ids[:START] + suffix
            row = read_json(result_path(directory, prefix))
            if (
                row["prefix_sha256"],
                row["context_sha256"],
                row["target_position"],
            ) != (digest(prefix), cache_digest, len(prefix)):
                raise ValueError(
                    f"Cached score identity mismatch: {result_path(directory, prefix)}"
                )
            row["archive"] = archive_comparison(ids, fixed, prefix, row)
            return row

        def launch(device, suffix):
            prefix = ids[:START] + suffix
            if result_path(directory, prefix).exists():
                read_score(suffix)
                print("REUSE_SCORE", f"position={len(prefix)}", flush=True)
                return
            label = f"p{len(prefix)}_{digest(prefix)[:12]}"
            launch_stage(
                cmd, label, device, ["--score-suffix", *map(str, suffix)], logs, lock
            )

        output, steps = greedy_chain(
            baseline["published_up"]["output_ids"],
            eos,
            len(args.devices),
            lambda jobs: distribute(args.devices, jobs, launch),
            read_score,
        )
        stop = "eos" if output[-1] in eos else "length"
        fresh = {
            "protocol": {
                "arm": ARM,
                "start": START,
                "max_new_tokens": LIMIT,
                **context,
                "cache_context_sha256": cache_digest,
            },
            "output_ids": output,
            "steps": steps,
            "finish": stop,
            **run_stats(ids[:START], output, stop),
        }
        validate_saved(fresh, ids, fixed, eos)
        check_shard(context)
        source = Path(context["baseline_dir"])
        if file_sha(report) != context["restored_sha256"] or any(
            file_sha(source / f"{arm}_{START}.json") != checksum
            for arm, checksum in context["baseline_sha256"].items()
        ):
            raise ValueError("Source reports changed during the run")
        for row in steps:
            print(
                "RESTORED_GREEDY_STEP",
                row["target_position"],
                json.dumps(row),
                flush=True,
            )
        comparison = {}
        for arm in ("archived_fp8", "published_up"):
            old = baseline[arm]["output_ids"]
            first = next(
                (START + i for i, (x, y) in enumerate(zip(old, output)) if x != y), None
            )
            comparison[arm] = {**baseline[arm], "first_divergence_from_restored": first}
        elapsed = round(monotonic() - started, 1)
        save(
            directory,
            "comparison.json",
            {ARM: fresh, "baselines": comparison, "elapsed_s": elapsed},
        )
        print(
            "RESTORED_GREEDY",
            json.dumps(
                {a: r["output_ids"] for a, r in {ARM: fresh, **comparison}.items()}
            ),
        )
        print("REPORT", directory / "comparison.json", "elapsed_s", elapsed, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--restored-report", type=Path, help="restored_108_*/comparison.json"
    )
    cli.add_argument(
        "--source-dir",
        type=Path,
        help="Completed local_greedy_4 directory (auto-detected)",
    )
    cli.add_argument("--devices", type=int, nargs="+", default=[4, 5, 6, 7])
    cli.add_argument(
        "--run-dir",
        type=Path,
        help="Reuse saved results and original inputs from this run directory",
    )
    cli.add_argument("--runtime-context", type=Path, help=argparse.SUPPRESS)
    cli.add_argument("--score-suffix", type=int, nargs="*", help=argparse.SUPPRESS)
    cli.add_argument("--device", type=int, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.score_suffix is not None:
        if args.run_dir is None or args.device is None or args.device < 0:
            cli.error("Worker requires --run-dir and --device")
        worker(args.run_dir, args.score_suffix, args.device, args.runtime_context)
    else:
        if (
            not (args.restored_report or args.run_dir)
            or min(args.devices) < 0
            or len(set(args.devices)) != len(args.devices)
        ):
            cli.error(
                "Supply --restored-report or --run-dir and distinct nonnegative device IDs"
            )
        run(args)


if __name__ == "__main__":
    main()
