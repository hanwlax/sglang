"""Propagate the L35 up projection's effective-weight contrast on the full GPQA 71 history."""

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
from verify_generic_l35_residual import save_tensor
from verify_generic_l35_up_audit import audit_source, load_audit
from verify_generic_l35_weight_swap_parallel import ARMS, FP8_UP, INT8_BASE
from verify_generic_l35_weight_term import build_weight_term
from verify_generic_o_proj_38l import save
from verify_generic_prefix_blocks import focus_rows

CONTROLS = {"int8": INT8_BASE, "fp8": FP8_UP}
DELTA_FILE = "weight_term.pt"


def sources(report):
    sha = file_sha(report)
    audit = read_json(report, sha)
    gate_path = Path(audit["gate_up_report"])
    gate_sha = audit["gate_up_report_sha256"]
    gate = read_json(gate_path, gate_sha)
    rows, refs = {}, {}
    for fmt in ("fp8", "int8"):
        source, provenance, _ = audit_source(gate_path, fmt, gate_sha)
        row, refs[fmt] = load_audit(report.parent, fmt, gate_sha)
        if row != audit["formats"][fmt] or any(
            row[k] != v for k, v in provenance.items()
        ):
            raise ValueError(f"{fmt}: audit archive disagrees with its gate/up source")
        rows[fmt] = row
    fp8_control = read_json(
        gate_path.parent / f"arm_{FP8_UP}.json", rows["fp8"]["gate_arm_sha256"][FP8_UP]
    )
    controls = {
        "int8": source.endpoints[CONTROLS["int8"]],
        "fp8": {k: fp8_control[k] for k in ("pairs", "scores")},
    }
    identity = {
        "protocol": "L35_up_full_history_signed_weight_term_v1",
        "audit_report": str(report),
        "audit_sha256": sha,
        "gate_up_report": str(gate_path),
        "gate_sha256": gate_sha,
        "input_sha256": rows["int8"]["input_sha256"],
        "norm_output_sha256": rows["int8"]["norm_output_sha256"],
        "delta_file": DELTA_FILE,
    }
    return source, identity, gate["meta"], controls, rows, refs


def make_cuts(hidden, normalized, readers, fmt, sign, delta, refs, positions):
    """Create the native control first. Apply a single signed delta before the activation."""
    gate = dense_projection(normalized, readers["int8"], MLP + ".gate_proj", int8=True)
    up = dense_projection(
        normalized, readers[fmt], MLP + ".up_proj", int8=fmt == "int8"
    )
    if (
        up.shape != gate.shape
        or up.shape != delta.shape
        or up.dtype != torch.bfloat16
        or gate.dtype != up.dtype
        or delta.device.type != "cpu"
        or delta.dtype != torch.float64
    ):
        raise ValueError(
            "Expected matching full BF16 gate/up tensors and the CPU FP64 delta"
        )

    def cut():
        act = dense_activation_from_gate_up(gate, up, torch.bfloat16)
        update = dense_projection(act, readers["int8"], MLP + ".down_proj", int8=True)
        if update.shape != hidden.shape or update.dtype != hidden.dtype:
            raise ValueError(
                "INT8 down projection and residual have different shapes or dtypes"
            )
        return (hidden + update).cpu()

    native_rows = torch.stack([up[p - 1].cpu() for p in positions])
    if not torch.equal(
        native_rows.view(torch.int16), refs[fmt]["live"].view(torch.int16)
    ):
        raise ValueError(
            f"{fmt}: native up output differs from the archived audit at target - 1"
        )
    control = cut()
    # Round once after adding the signed FP64 term. Only the CPU handles FP64 tensors.
    for start in range(0, len(up), 256):
        piece = slice(start, start + 256)
        mixed = up[piece].cpu().double().add_(delta[piece], alpha=sign).to(up.dtype)
        if not torch.isfinite(mixed).all():
            raise ValueError("Nonfinite up after changing the weight term")
        up[piece].copy_(mixed)
    mixed_rows = torch.stack([up[p - 1].cpu() for p in positions])
    other = "fp8" if fmt == "int8" else "int8"
    remaining = (
        (mixed_rows.double() - refs[other]["live"].double()).square().mean(1).sqrt()
    )
    return (
        control,
        cut(),
        dict(zip(map(str, positions), remaining.tolist(), strict=True)),
    )


def validate_case(row, arm, prepared, source, controls):
    fmt, _ = ARMS[arm]
    if (
        row["arm"] != arm
        or tuple(row["stages"]) != ARMS[arm]
        or row["prepared_sha256"] != prepared
        or row["control_arm"] != CONTROLS[fmt]
        or row["control_readout"] != controls[fmt]
        or row["focus"]
        != focus_rows(
            row["pairs"],
            row["scores"],
            source.ids,
            source.marks["before"]["target_position"],
        )
    ):
        raise ValueError(f"{arm}: operand provenance, full control or scores disagree")


@torch.inference_mode()
def run_worker(report, run, device, arm=None, threads=8):
    source, identity, gate_meta, controls, rows, refs = sources(report)
    setting = gate_meta["requant_block_fp8"]
    if os.environ.setdefault("SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8", setting) != setting:
        raise ValueError("FP8 requant setting differs from the gate/up archive")
    run.mkdir(exist_ok=True)
    meta = run / "meta.json"
    path = run / DELTA_FILE
    if meta.exists():
        manifest = read_json(meta)
        if any(manifest[k] != v for k, v in identity.items()):
            raise ValueError(
                "Run was prepared for different operands or an earlier audit"
            )
        if file_sha(path) != manifest["delta_file_sha256"]:
            raise ValueError("Prepared full-history weight term changed")
        if arm is None:
            print("REUSED", meta, flush=True)
            return
        prepared = file_sha(meta)
        result = run / f"arm_{arm}.json"
        if result.exists():
            validate_case(read_json(result), arm, prepared, source, controls)
            print("REUSED", result, flush=True)
            return
    elif arm is not None:
        raise ValueError("Run --prepare before scoring")

    import sgl_kernel_npu  # noqa: F401 - register CANN vendor before device setup
    import torch_npu  # noqa: F401

    dev = torch.device(f"npu:{device}")
    torch.npu.set_device(dev)
    readers, hidden = inputs(source, dev)
    values, norm = norm_observations(hidden, readers)
    if (
        norm != gate_meta["norm"]
        or projection_metadata(readers) != gate_meta["projections"]
    ):
        raise ValueError(
            "Full shared input or checkpoint projection changed since gate/up crossover"
        )
    normalized = values["fp8"]
    del values
    if arm is None:
        delta, stats = build_weight_term(
            normalized, readers, rows, refs, threads=threads
        )
        delta_sha = save_tensor(run, path.name, delta)
        save(
            run,
            meta.name,
            {**identity, "weight_term": stats, "delta_file_sha256": delta_sha},
        )
        print("PREPARED", meta, flush=True)
        return

    delta = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    fmt, sign = ARMS[arm]
    native, mixed, remaining = make_cuts(
        hidden,
        normalized,
        readers,
        fmt,
        sign,
        delta,
        refs,
        rows[fmt]["target_positions"],
    )
    del delta, hidden, normalized
    score = int8_suffix_scorer(source, dev, readers["int8"], mixed.shape)
    control = score(native)
    del native
    if control != controls[fmt]:
        raise ValueError(
            f"{arm}: failed to reproduce {CONTROLS[fmt]} 96 scores and three pairs"
        )
    print("VERIFIED", CONTROLS[fmt], "96 scores and 3 pairs", flush=True)
    readout = score(mixed)
    row = {
        "arm": arm,
        "stages": list(ARMS[arm]),
        "device": device,
        "prepared_sha256": prepared,
        "control_arm": CONTROLS[fmt],
        "control_readout": control,
        "focus_up_rms_to_opposite_native": remaining,
        **readout,
        "focus": focus_rows(
            readout["pairs"],
            readout["scores"],
            source.ids,
            source.marks["before"]["target_position"],
        ),
    }
    validate_case(row, arm, prepared, source, controls)
    save(run, result.name, row)
    print("SCORED", arm, result, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--audit-report", required=True, type=Path)
    cli.add_argument("--run-dir", required=True, type=Path)
    cli.add_argument("--device", required=True, type=int)
    cli.add_argument("--cpu-threads", type=int, default=8)
    task = cli.add_mutually_exclusive_group(required=True)
    task.add_argument("--prepare", action="store_true")
    task.add_argument("--arm", choices=tuple(ARMS))
    args = cli.parse_args()
    if args.cpu_threads < 1 or args.device < 0:
        cli.error("--cpu-threads must be positive and --device nonnegative")
    run_worker(
        args.audit_report.resolve(strict=True),
        args.run_dir,
        args.device,
        args.arm,
        args.cpu_threads,
    )


if __name__ == "__main__":
    main()
