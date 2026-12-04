"""Audit L35 dense0 up_proj for one checkpoint on the archived GPQA 71 input."""

import argparse
import os
import tempfile
from pathlib import Path

import torch
from verify_38layer_stream import dense0_post_attention_norm
from verify_generic_int8_38l import FOCUS
from verify_generic_l35_branches import file_sha, read_json
from verify_generic_l35_dense import LAYER, MLP, digest, inputs
from verify_generic_l35_gate_up import sources, validate_case
from verify_generic_l35_gate_up_parallel import (
    ARM_STAGES,
    FP8_ENDPOINT,
    INT8_ENDPOINT,
    summarize,
)
from verify_generic_l35_up_reference import build_reference, reference_metrics
from verify_generic_o_proj_38l import save

PROTOCOL = "L35_dense0_up_native_operand_audit_v1"


def audit_source(report, fmt, report_sha):
    gate = read_json(report, report_sha)
    prepared = gate["prepared_sha256"]
    meta = read_json(report.parent / "meta.json", prepared)
    dense_path = Path(meta["dense_report"])
    source, reconstructed, endpoints = sources(dense_path)
    if meta != reconstructed or gate["meta"] != meta:
        raise ValueError("Gate/up report differs from its validated dense0 archive")
    dense = read_json(dense_path, meta["dense_sha256"])
    for arm in (INT8_ENDPOINT, FP8_ENDPOINT):
        if gate["cases"][arm] != dense["cases"][arm]:
            raise ValueError(
                f"Gate/up endpoint disagrees with its dense0 source: {arm}"
            )
    arm_hashes = {}
    for arm in ARM_STAGES:
        path = report.parent / f"arm_{arm}.json"
        arm_hashes[arm] = file_sha(path)
        row = read_json(path, arm_hashes[arm])
        validate_case(row, arm, prepared, source, endpoints)
        if row["focus"] != gate["cases"][arm]:
            raise ValueError(f"Gate/up archive disagrees with its scored arm: {arm}")
    if summarize(gate["cases"], dense["effects"]) != gate["effects"]:
        raise ValueError("Gate/up summary disagrees with its four validated arms")

    identity = {
        "protocol": PROTOCOL,
        "format": fmt,
        "gate_up_report": str(report),
        "gate_up_report_sha256": report_sha,
        "gate_arm_sha256": arm_hashes,
        "model": str(source.models[fmt]),
        "input_sha256": meta["history_sha256"],
        "input_length": len(source.ids),
        "attn0_sha256": source.operands["attn0.pt"][1],
        "norm_output_sha256": meta["norm"]["output_sha256"][fmt],
        "checkpoint_up_proj": meta["projections"][fmt]["up_proj"],
        "requant_block_fp8": meta["requant_block_fp8"],
        "target_positions": list(FOCUS),
        "input_positions": [pos - 1 for pos in FOCUS],
        "target_ids": [source.ids[pos] for pos in FOCUS],
        "input_ids": [source.ids[pos - 1] for pos in FOCUS],
    }
    return source, identity, meta["norm"]


def check_weight(reader, fmt, expected):
    prefix = MLP + ".up_proj"
    if fmt == "int8":
        weight, scale = reader.operands(prefix)
        scale_key = "weight_scale"
    else:
        weight = reader.get_raw(prefix + ".weight")
        scale_key = "weight_scale_inv"
        key = f"{prefix}.{scale_key}"
        scale = reader.get_raw(key) if reader.has(key) else None
    actual = {"scale_key": scale_key if scale is not None else None}
    for label, value in (("weight", weight), ("scale", scale)):
        actual[f"{label}_sha256"] = digest(value) if value is not None else None
        actual[f"{label}_shape"] = list(value.shape) if value is not None else None
        actual[f"{label}_dtype"] = str(value.dtype) if value is not None else None
    if actual != expected:
        raise ValueError(f"{fmt} checkpoint up_proj differs from the gate/up archive")


def saved_metrics(ref):
    # Parallel CPU reductions can change the last FP64 bit. Use the same order
    # when writing and reopening the report on hosts with different thread counts.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return reference_metrics(ref, FOCUS)
    finally:
        torch.set_num_threads(threads)


def load_audit(run, fmt, report_sha):
    row = read_json(run / f"audit_{fmt}.json")
    vectors = run / f"audit_{fmt}.pt"
    if (
        row["protocol"] != PROTOCOL
        or row["format"] != fmt
        or row["gate_up_report_sha256"] != report_sha
        or row["target_positions"] != list(FOCUS)
        or row["input_positions"] != [pos - 1 for pos in FOCUS]
        or row["vectors_file"] != vectors.name
        or row["vectors_sha256"] != file_sha(vectors)
    ):
        raise ValueError(f"{fmt}: inconsistent audit identity or vector file")
    ref = torch.load(vectors, map_location="cpu", weights_only=True)
    for key in ("codes", "x_scale"):
        actual = digest(ref[key]) if ref[key] is not None else None
        if actual != row["sampled_quantizer_sha256"][key]:
            raise ValueError(f"{fmt}: captured {key} differs from its saved digest")
    width, features = row["checkpoint_up_proj"]["weight_shape"]
    expected_shape = (len(FOCUS), width)
    witness = row["metadata"]
    if (
        witness["projection"] != MLP + ".up_proj"
        or witness["predictor_rows"] != row["input_positions"]
        or witness["full_replay_equal"] is not True
        or witness["input_shape"] != [row["input_length"], features]
        or witness["output_shape"] != [row["input_length"], width]
        or ref["x"].shape != (len(FOCUS), features)
        or ref["x"].dtype != torch.bfloat16
        or any(
            ref[k].shape != expected_shape
            for k in ("live", "rounded", "linear", "native")
        )
        or digest(ref["x"]) != row["sampled_input_sha256"]
        or digest(ref["live"]) != row["sampled_live_sha256"]
        or saved_metrics(ref) != row["reference"]
    ):
        raise ValueError(
            f"{fmt}: saved vectors disagree with the reported input, live output or metrics"
        )
    return row, ref


def store_reference(vectors, ref):
    # Clone the selected rows so serializing a view cannot retain a full-sequence storage.
    compact = {
        k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in ref.items()
    }
    with tempfile.NamedTemporaryFile(dir=vectors.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        torch.save(compact, tmp)
        tmp.replace(vectors)
    finally:
        tmp.unlink(missing_ok=True)


@torch.inference_mode()
def run_worker(report, run, fmt, device):
    from verify_generic_l35_up_operands import capture_up

    # The reference multiplies just three CPU rows per tile in each worker.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    report_sha = file_sha(report)
    source, identity, norm = audit_source(report, fmt, report_sha)
    run.mkdir(exist_ok=True)
    name = f"audit_{fmt}.json"
    if (run / name).exists():
        cached, _ = load_audit(run, fmt, report_sha)
        if any(cached[k] != v for k, v in identity.items()):
            raise ValueError(f"{fmt}: cached audit disagrees with the gate/up archive")
        print("REUSED", fmt, run / name, flush=True)
        return

    setting = identity["requant_block_fp8"]
    if os.environ.setdefault("SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8", setting) != setting:
        raise ValueError("FP8 requant setting differs from the archive")
    import sgl_kernel_npu  # noqa: F401 - register CANN vendors before device setup
    import torch_npu  # noqa: F401

    dev = torch.device(f"npu:{device}")
    torch.npu.set_device(dev)
    readers, hidden = inputs(source, dev)
    reader = readers[fmt]
    check_weight(reader, fmt, identity["checkpoint_up_proj"])
    normalized, weight, eps = dense0_post_attention_norm(hidden, reader, LAYER)
    if (
        eps != norm["eps"][fmt]
        or normalized.dtype != torch.bfloat16
        or list(normalized.shape) != norm["output_shape"]
        or digest(normalized) != identity["norm_output_sha256"]
        or digest(weight) != norm["weight_sha256"][fmt]
    ):
        raise ValueError(
            f"{fmt}: full L35 dense0 norm differs from original gate/up replay"
        )
    del hidden, weight
    rows = identity["input_positions"]
    sampled = torch.stack([normalized[i].cpu() for i in rows])
    operands = capture_up(reader, normalized, rows, int8=fmt == "int8")
    if operands["x"].dtype != sampled.dtype or not torch.equal(operands["x"], sampled):
        raise ValueError(
            f"{fmt}: captured input does not equal the archived norm at target - 1"
        )
    del normalized, sampled
    ref = build_reference(operands)
    metadata = operands["metadata"]
    ref.update({k: operands[k] for k in ("codes", "x_scale")})
    del operands
    metrics = saved_metrics(ref)
    if file_sha(report) != report_sha:
        raise ValueError("Gate/up report changed during the audit")
    vectors = run / f"audit_{fmt}.pt"
    store_reference(vectors, ref)
    row = {
        **identity,
        "device": device,
        "metadata": metadata,
        "reference": metrics,
        "sampled_input_sha256": digest(ref["x"]),
        "sampled_live_sha256": digest(ref["live"]),
        "sampled_quantizer_sha256": {
            k: digest(ref[k]) if ref[k] is not None else None
            for k in ("codes", "x_scale")
        },
        "vectors_file": vectors.name,
        "vectors_sha256": file_sha(vectors),
    }
    save(run, name, row)
    print("AUDITED", fmt, run / name, metrics["pooled"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gate-up-report", type=Path, required=True)
    cli.add_argument("--run-dir", type=Path, required=True)
    cli.add_argument("--format", choices=("fp8", "int8"), required=True)
    cli.add_argument("--device", type=int, required=True)
    args = cli.parse_args()
    if args.device < 0:
        cli.error("--device requires a nonnegative logical NPU index")
    run_worker(
        args.gate_up_report.resolve(strict=True), args.run_dir, args.format, args.device
    )


if __name__ == "__main__":
    main()
