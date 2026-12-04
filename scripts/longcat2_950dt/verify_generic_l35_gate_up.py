"""Swap L35 gate and up independently on the same normalized full GPQA 71 history."""

import argparse
import os
from pathlib import Path

import torch
from verify_38layer_stream import dense_activation_from_gate_up, dense_projection
from verify_generic_l35_branches import file_sha, read_json
from verify_generic_l35_dense import (
    MLP,
    inputs,
    int8_suffix_scorer,
    norm_observations,
    projection_metadata,
)
from verify_generic_l35_dense import (
    sources as residual_sources,
)
from verify_generic_l35_dense import (
    validate_case as validate_dense_case,
)
from verify_generic_l35_gate_up_parallel import ARM_STAGES, FP8_ENDPOINT, INT8_ENDPOINT
from verify_generic_o_proj_38l import save
from verify_generic_prefix_blocks import focus_rows

CONTROL = {"fp8_gate": FP8_ENDPOINT, "fp8_up": INT8_ENDPOINT}


def sources(report):
    dense = read_json(report)
    meta_sha = dense["prepared_sha256"]
    meta = read_json(report.parent / "meta.json", meta_sha)
    source = residual_sources(Path(meta["residual_report"]))
    if (
        meta != dense["meta"]
        or any(meta[k] != v for k, v in source.identity.items())
        or meta["norm"]["output_equal"] is not True
    ):
        raise ValueError(
            "Expected the matched-input dense0 archive with equal RMSNorm outputs"
        )

    endpoints = {INT8_ENDPOINT: source.endpoints[INT8_ENDPOINT]}
    arm_hashes = {}
    for arm in ("fp8_front", "fp8_down"):
        path = report.parent / f"arm_{arm}.json"
        row = read_json(path)
        validate_dense_case(row, arm, meta_sha, source)
        if row["focus"] != dense["cases"][arm]:
            raise ValueError(f"Dense0 archive disagrees with {arm} focus scores")
        if arm == FP8_ENDPOINT:
            endpoints[arm] = {k: row[k] for k in ("pairs", "scores")}
        arm_hashes[arm] = file_sha(path)
    for arm, readout in endpoints.items():
        rows = focus_rows(
            readout["pairs"],
            readout["scores"],
            source.ids,
            source.marks["before"]["target_position"],
        )
        if rows != dense["cases"][arm]:
            raise ValueError(f"Dense0 report disagrees with its {arm} endpoint")

    manifest = {
        "protocol": "L35_gate_up_cross_fixed_int8_down_suffix_v1",
        "dense_report": str(report),
        "dense_sha256": file_sha(report),
        "dense_arms_sha256": arm_hashes,
        "history_sha256": source.identity["history_sha256"],
        "requant_block_fp8": source.identity["requant_block_fp8"],
        "norm": meta["norm"],
        "projections": meta["projections"],
    }
    return source, manifest, endpoints


def gate_cuts(arm, hidden, normalized, readers):
    """Construct the archived and mixed dense0 cuts with the same gate on this card."""
    gate_fmt, up_fmt = ARM_STAGES[arm]
    gate = dense_projection(
        normalized, readers[gate_fmt], MLP + ".gate_proj", int8=gate_fmt == "int8"
    )

    def make_cut(fmt):
        up = dense_projection(
            normalized, readers[fmt], MLP + ".up_proj", int8=fmt == "int8"
        )
        if (
            gate.shape != up.shape
            or gate.dtype != up.dtype
            or gate.dtype != torch.bfloat16
        ):
            raise ValueError(
                "Expected matching full-sequence BF16 gate and up projections"
            )
        activation = dense_activation_from_gate_up(gate, up, torch.bfloat16)
        update = dense_projection(
            activation, readers["int8"], MLP + ".down_proj", int8=True
        )
        if update.shape != hidden.shape or update.dtype != hidden.dtype:
            raise ValueError("INT8 down projection must match the restored residual")
        return (hidden + update).cpu()

    return make_cut(gate_fmt), make_cut(up_fmt)


def validate_case(row, arm, prepared, source, endpoints):
    control = CONTROL[arm]
    if (
        row["arm"] != arm
        or tuple(row["stages"]) != ARM_STAGES[arm]
        or row["prepared_sha256"] != prepared
        or row["control_arm"] != control
        or row["control_readout"] != endpoints[control]
        or row["focus"]
        != focus_rows(
            row["pairs"],
            row["scores"],
            source.ids,
            source.marks["before"]["target_position"],
        )
    ):
        raise ValueError(f"{arm}: inconsistent provenance, endpoint or scores")


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dense-report", required=True, type=Path)
    cli.add_argument("--run-dir", required=True, type=Path)
    cli.add_argument("--device", type=int, default=0)
    phase = cli.add_mutually_exclusive_group(required=True)
    phase.add_argument("--prepare", action="store_true")
    phase.add_argument("--arm", choices=tuple(ARM_STAGES))
    args = cli.parse_args()

    source, manifest, endpoints = sources(args.dense_report.resolve(strict=True))
    setting = manifest["requant_block_fp8"]
    if os.environ.setdefault("SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8", setting) != setting:
        raise ValueError("FP8 requant setting differs from the dense0 archive")
    run = args.run_dir
    run.mkdir(exist_ok=True)
    meta = run / "meta.json"
    if meta.exists() and read_json(meta) != manifest:
        raise ValueError(
            "Run directory was prepared for a different gate/up comparison"
        )
    if args.prepare:
        for name in (
            "attn0.pt",
            "attn0_topk.pt",
            "int8_dense1.pt",
            "int8_moe_with_identity.pt",
        ):
            path, expected = source.operands[name]
            if file_sha(path) != expected:
                raise ValueError(f"Archived operand changed: {path}")
        if not meta.exists():
            save(run, meta.name, manifest)
        print(
            "VERIFIED dense0 endpoints, full-sequence operands and shared RMSNorm archive",
            flush=True,
        )
        return
    if not meta.exists():
        raise ValueError("Run --prepare before scoring")
    arm, prepared = args.arm, file_sha(meta)
    result = run / f"arm_{arm}.json"
    if result.exists():
        validate_case(read_json(result), arm, prepared, source, endpoints)
        print("REUSED", result, flush=True)
        return

    import sgl_kernel_npu  # noqa: F401 - register CANN vendors before device setup
    import torch_npu  # noqa: F401

    dev = torch.device(f"npu:{args.device}")
    torch.npu.set_device(dev)
    readers, hidden = inputs(source, dev)
    normalized, norm = norm_observations(hidden, readers)
    if (
        norm != manifest["norm"]
        or projection_metadata(readers) != manifest["projections"]
    ):
        raise ValueError(
            f"{arm}: full-sequence RMSNorm or projection operands differ from archive"
        )
    native, mixed = gate_cuts(arm, hidden, normalized["fp8"], readers)
    del normalized, hidden
    score_cut = int8_suffix_scorer(source, dev, readers["int8"], mixed.shape)
    control = CONTROL[arm]
    control_readout = score_cut(native)
    if control_readout != endpoints[control]:
        raise ValueError(
            f"{arm}: {control} differs from its archived 96 scores and three pairs"
        )
    print("VERIFIED", control, "96 scores and 3 pairs", flush=True)
    del native
    readout = score_cut(mixed)
    row = {
        "arm": arm,
        "stages": list(ARM_STAGES[arm]),
        "device": args.device,
        "prepared_sha256": prepared,
        "control_arm": control,
        "control_readout": control_readout,
        **readout,
        "focus": focus_rows(
            readout["pairs"],
            readout["scores"],
            source.ids,
            source.marks["before"]["target_position"],
        ),
    }
    validate_case(row, arm, prepared, source, endpoints)
    save(run, result.name, row)
    print("SCORED", arm, result, flush=True)


if __name__ == "__main__":
    main()
