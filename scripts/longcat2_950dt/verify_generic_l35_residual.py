"""Replay the attn0 and dense0 cut points inside L35 on the fixed GPQA 71 history."""

import argparse
import os
from pathlib import Path

import torch
from verify_38layer_stream import run_streaming_38layer
from verify_generic_int8_38l import Int8Reader
from verify_generic_int8_suffix import Int8Suffix
from verify_generic_l35_branches import (
    file_sha,
    load_sources,
    load_tensor,
    read_json,
    validate_result,
)
from verify_generic_l35_residual_parallel import ARM_STAGES
from verify_generic_o_proj_38l import save
from verify_generic_prefix_blocks import focus_rows


def load_run(report):
    branches = read_json(report)
    old = read_json(report.parent / "meta.json", branches["prepared_sha256"])
    if old != branches["meta"]:
        raise ValueError("L35 report and operand manifest disagree")
    prefix = Path(old["prefix_report"])
    source, ids, marks, models, _, comp, controls, _ = load_sources(prefix)
    if any(old[k] != v for k, v in source.items()):
        raise ValueError("L35 operands and prefix archive describe different runs")
    endpoint_hashes = {}
    for key in ("int8_control", "post_attn1_residual"):
        path = report.parent / f"arm_{key}.json"
        data = read_json(path)
        validate_result(
            data,
            key,
            branches["prepared_sha256"],
            controls,
            ids,
            marks["before"]["target_position"],
        )
        if data["focus"] != branches["cases"][key]:
            raise ValueError(f"{key} endpoint differs from L35 report")
        endpoint_hashes[key] = file_sha(path)
    identity = {
        "protocol": "fp8_L34_L35_residual_cuts_int8_suffix_v1",
        "branch_report": str(report),
        "branch_sha256": file_sha(report),
        "prepared_branches_sha256": branches["prepared_sha256"],
        "endpoint_sha256": endpoint_hashes,
    }
    return identity, old, ids, marks, models, comp, prefix.parent / "fp8_L34.pt"


def checked_tensor(path, digest):
    if file_sha(path) != digest:
        raise ValueError(f"Operand changed: {path}")
    return load_tensor(path)


def save_tensor(run, name, tensor):
    path = run / name
    tmp = path.with_suffix(".tmp")
    torch.save(tensor.detach().cpu(), tmp)
    tmp.replace(path)
    return file_sha(path)


def validate_arm(row, arm, prepared_sha, ids, start):
    if (row["arm"], tuple(row["stages"]), row["prepared_sha256"]) != (
        arm,
        tuple(ARM_STAGES[arm]),
        prepared_sha,
    ) or row["focus"] != focus_rows(row["pairs"], row["scores"], ids, start):
        raise ValueError(f"Cached {arm} does not match its cut, scores or prepared run")


BOUNDARIES = {"attn0.pt", "attn0_topk.pt", "dense0.pt"}


def prepare_boundaries(run, hidden, expected_post, stream):
    digests = {}
    observed = []

    def capture(stage, value, topk):
        observed.append(stage)
        if value.shape != expected_post.shape or value.dtype != torch.bfloat16:
            raise ValueError(f"Wrong L35 residual shape/dtype at {stage}")
        if stage == "attn0":
            if (
                topk.ndim != 2
                or topk.size(0) != hidden.size(0)
                or topk.dtype != torch.int32
            ):
                raise ValueError("Wrong FP8 attn0 sparse-index dimensions or dtype")
            digests["attn0_topk.pt"] = save_tensor(run, "attn0_topk.pt", topk)
        if stage in ("attn0", "dense0"):
            name = f"{stage}.pt"
            digests[name] = save_tensor(run, name, value)
        elif stage == "attn1" and not torch.equal(value.cpu(), expected_post):
            raise ValueError(
                "FP8 L35 attn1 residual differs from archived full sequence"
            )

    stream("fp8", 35, 36, hidden, record_residual_stage=capture)
    if observed != ["attn0", "dense0", "attn1"] or set(digests) != BOUNDARIES:
        raise ValueError(f"Incomplete residual capture: {observed}")
    return digests


def continue_to_attn1(stream, fmt, cut, hidden, topk):
    post = None

    def capture(stage, value, _):
        nonlocal post
        if stage == "attn1":
            post = value.detach()

    stream(
        fmt,
        35,
        36,
        hidden,
        resume_after=cut,
        attn0_topk=topk,
        record_residual_stage=capture,
    )
    if post is None or post.shape != hidden.shape or post.dtype != torch.bfloat16:
        raise ValueError(f"{cut}: missing or invalid {fmt} attn1 output")
    return post


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--branch-report", required=True, type=Path)
    cli.add_argument("--run-dir", required=True, type=Path)
    cli.add_argument("--device", type=int, default=0)
    phase = cli.add_mutually_exclusive_group(required=True)
    phase.add_argument("--prepare", action="store_true")
    phase.add_argument("--arm", choices=tuple(ARM_STAGES))
    args = cli.parse_args()
    report, run, arm = args.branch_report.resolve(), args.run_dir, args.arm
    identity, old, ids, marks, models, comp, boundary = load_run(report)
    flag = "SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8"
    if (
        os.environ.setdefault(flag, old["requant_block_fp8"])
        != old["requant_block_fp8"]
    ):
        raise ValueError("FP8 requant setting differs from the L35 archive")
    run.mkdir(exist_ok=True)
    manifest = run / "meta.json"
    if manifest.exists():
        saved = read_json(manifest)
        if (
            any(saved[k] != v for k, v in identity.items())
            or set(saved["boundaries"]) != BOUNDARIES
        ):
            raise ValueError("Saved residual cuts differ from this experiment")
        if args.prepare:
            for name, digest in saved["boundaries"].items():
                if file_sha(run / name) != digest:
                    raise ValueError(f"Cached cutoff changed: {name}")
            print("REUSED", manifest, flush=True)
            return
    elif not args.prepare:
        raise ValueError(f"Missing prepared residual cuts: {manifest}")

    scorer = Int8Suffix("int8", ids, marks)
    if arm:
        prepared_sha = file_sha(manifest)
        result = run / f"arm_{arm}.json"
        if result.exists():
            validate_arm(read_json(result), arm, prepared_sha, ids, scorer.start)
            print("REUSED", result, flush=True)
            return

    import sgl_kernel_npu  # noqa: F401 - register CANN vendors before device setup
    import torch_npu  # noqa: F401

    dev = torch.device(f"npu:{args.device}")
    torch.npu.set_device(dev)
    tokens = torch.tensor(ids, dtype=torch.int32)
    int8 = None
    if arm:
        int8 = Int8Reader(models["int8"])
        if int8.preflight() != comp["scale_counts"]:
            raise ValueError("INT8 scale coverage differs from the archive")

    def stream(fmt, start, end, hidden, **kwargs):
        run_streaming_38layer(
            models[fmt],
            dev,
            tokens,
            start,
            end,
            1,
            comp["expert_chunk"],
            None,
            initial_hidden=hidden,
            int8_reader=int8 if fmt == "int8" else None,
            **kwargs,
        )

    def archived(name):
        return checked_tensor(report.parent / name, old["operands"][name])

    expected_post = archived("fp8_post_attn1_residual.pt")
    if args.prepare:
        hidden = checked_tensor(boundary, old["input_sha256"])
        digests = prepare_boundaries(run, hidden, expected_post, stream)
        save(run, manifest.name, {**identity, "boundaries": digests})
        print(
            "VERIFIED FP8 L35 residual and saved both cuts with attn0 indices",
            flush=True,
        )
        return

    cut = "attn0" if arm == "fp8_attn0" else "dense0"
    name = f"{cut}.pt"
    hidden = checked_tensor(run / name, saved["boundaries"][name])
    topk = checked_tensor(run / "attn0_topk.pt", saved["boundaries"]["attn0_topk.pt"])

    # Check the restored sparse indices and hidden state on this worker's actual device.
    if not torch.equal(
        continue_to_attn1(stream, "fp8", cut, hidden, topk).cpu(), expected_post
    ):
        raise ValueError(
            f"{arm}: same-format restored FP8 residual differs from archive"
        )
    del expected_post
    print("VERIFIED full-sequence FP8 continuation from", cut, flush=True)
    post = continue_to_attn1(stream, "int8", cut, hidden, topk)
    dense = archived("int8_dense1.pt").to(dev)
    moe = archived("int8_moe_with_identity.pt").to(dev)
    merged = ((post + dense) + moe).cpu()
    del post, dense, moe, hidden, topk
    stream("int8", 36, 38, merged, loop_replay=scorer)
    row = {
        "arm": arm,
        "device": args.device,
        "stages": list(ARM_STAGES[arm]),
        "prepared_sha256": prepared_sha,
        "pairs": scorer.pairs,
        "scores": scorer.scores,
        "focus": focus_rows(scorer.pairs, scorer.scores, ids, scorer.start),
    }
    save(run, result.name, row)
    print("SCORED", arm, result, flush=True)


if __name__ == "__main__":
    main()
