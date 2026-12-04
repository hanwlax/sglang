"""Replay L35 dense0 on one archived FP8 attn0 result and score the INT8 suffix."""

import argparse
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from verify_38layer_stream import (
    dense0_post_attention_norm,
    dense_gate_up_activation,
    dense_projection,
    run_streaming_38layer,
)
from verify_cpu_ref import SafetensorsReader
from verify_generic_int8_38l import Int8Reader
from verify_generic_int8_suffix import Int8Suffix
from verify_generic_l35_branches import file_sha, read_json
from verify_generic_l35_dense_parallel import (
    ARM_STAGES,
    FP8_ENDPOINT,
    INT8_ENDPOINT,
    active_specs,
)
from verify_generic_l35_residual import (
    BOUNDARIES,
    checked_tensor,
    continue_to_attn1,
    load_run,
    validate_arm,
)
from verify_generic_o_proj_38l import save
from verify_generic_prefix_blocks import focus_rows

LAYER = "model.layers.35"
MLP = LAYER + ".mlps.0"
CONTROL = {"fp8_front": FP8_ENDPOINT, "fp8_down": INT8_ENDPOINT}


@dataclass
class Sources:
    identity: dict
    operands: dict
    endpoints: dict
    ids: list
    marks: dict
    models: dict
    comparison: dict


def sources(report):
    residual = read_json(report)
    meta_sha = residual["prepared_sha256"]
    meta = read_json(report.parent / "meta.json", meta_sha)
    branch_report = Path(meta["branch_report"])
    prior, branch, ids, marks, models, comp, _ = load_run(branch_report)
    if (
        meta != residual["meta"]
        or any(meta[k] != v for k, v in prior.items())
        or set(meta["boundaries"]) != BOUNDARIES
    ):
        raise ValueError("Residual operands differ from their branch archive")
    endpoints = {}
    endpoint_sha = {}
    for name in (INT8_ENDPOINT, FP8_ENDPOINT):
        path = report.parent / f"arm_{name}.json"
        row = read_json(path)
        validate_arm(row, name, meta_sha, ids, marks["before"]["target_position"])
        if row["focus"] != residual["cases"][name]:
            raise ValueError(f"Residual report changed its {name} endpoint")
        endpoints[name] = {k: row[k] for k in ("pairs", "scores")}
        endpoint_sha[name] = file_sha(path)
    identity = {
        "protocol": "fp8_attn0_L35_dense_cross_int8_suffix_v1",
        "residual_report": str(report),
        "residual_sha256": file_sha(report),
        "endpoint_sha256": endpoint_sha,
        "history_sha256": branch["history_sha256"],
        "requant_block_fp8": branch["requant_block_fp8"],
    }
    operands = {
        name: (report.parent / name, digest)
        for name, digest in meta["boundaries"].items()
    }
    for name in ("int8_dense1.pt", "int8_moe_with_identity.pt"):
        operands[name] = (branch_report.parent / name, branch["operands"][name])
    return Sources(identity, operands, endpoints, ids, marks, models, comp)


def digest(tensor):
    data = tensor.detach().contiguous().cpu().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def projection_metadata(readers):
    result = {}
    for fmt, reader in readers.items():
        result[fmt] = {}
        for part in ("gate_proj", "up_proj", "down_proj"):
            name = f"{MLP}.{part}"
            if fmt == "int8":
                w, scale = reader.operands(name)
                scale_key = "weight_scale"
            else:
                w = reader.get_raw(name + ".weight")
                scale_key = "weight_scale_inv"
                key = name + "." + scale_key
                scale = reader.get_raw(key) if reader.has(key) else None
            result[fmt][part] = {
                "weight_dtype": str(w.dtype),
                "weight_shape": list(w.shape),
                "weight_sha256": digest(w),
                "scale_key": scale_key if scale is not None else None,
                "scale_dtype": str(scale.dtype) if scale is not None else None,
                "scale_shape": list(scale.shape) if scale is not None else None,
                "scale_sha256": digest(scale) if scale is not None else None,
            }
    return result


def norm_observations(hidden, readers):
    normalized, weights, eps = {}, {}, {}
    for fmt, reader in readers.items():
        value, weight, eps[fmt] = dense0_post_attention_norm(hidden, reader, LAYER)
        if (
            value.shape != hidden.shape
            or value.dtype != torch.bfloat16
            or weight.shape != (hidden.shape[1],)
            or weight.dtype != torch.bfloat16
        ):
            raise ValueError(f"Wrong {fmt} RMSNorm weight or full-sequence output")
        normalized[fmt] = value
        weights[fmt] = weight
    result = {"eps": eps, "eps_equal": eps["fp8"] == eps["int8"]}
    for label, tensors in (("output", normalized), ("weight", weights)):
        left = tensors["fp8"].detach().contiguous().cpu()
        right = tensors["int8"].detach().contiguous().cpu()
        hashes = {fmt: digest(t) for fmt, t in (("fp8", left), ("int8", right))}
        equal = hashes["fp8"] == hashes["int8"]
        result[label + "_sha256"] = hashes
        result[label + "_equal"] = equal
        result[label + "_shape"] = list(left.shape)
        changed = 0
        square_sum = max_abs = 0.0
        if not equal:
            # Bound temporary storage for the full [9538, hidden_size] activations.
            for a, b in zip(left.split(128), right.split(128), strict=True):
                changed += int(
                    torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16))
                )
                delta = a.float() - b.float()
                square_sum += float(delta.square().sum(dtype=torch.float64))
                max_abs = max(max_abs, float(delta.abs().max()))
        result[label + "_different_values"] = changed
        result[label + "_difference_rms"] = math.sqrt(square_sum / left.numel())
        result[label + "_max_abs_difference"] = max_abs
    return normalized, result


def dense_cut(hidden, normalized, readers, stages):
    norm, front, down = stages
    activation = dense_gate_up_activation(
        normalized[norm], readers[front], MLP, int8=front == "int8"
    )
    update = dense_projection(
        activation, readers[down], MLP + ".down_proj", int8=down == "int8"
    )
    if update.dtype != hidden.dtype or update.shape != hidden.shape:
        raise ValueError("Dense0 update must match the restored BF16 residual")
    return (hidden + update).cpu()


def score(cut, topk, dense, moe, source, stream):
    post = continue_to_attn1(stream, "int8", "dense0", cut, topk)
    merged = ((post + dense) + moe).cpu()
    del post
    scorer = Int8Suffix("int8", source.ids, source.marks)
    stream("int8", 36, 38, merged, loop_replay=scorer)
    return {"pairs": scorer.pairs, "scores": scorer.scores}


def validate_case(row, arm, prepared, source):
    name = CONTROL.get(arm)
    expected = source.endpoints[name] if name is not None else None
    if (
        row["arm"] != arm
        or tuple(row["stages"]) != ARM_STAGES[arm]
        or row["prepared_sha256"] != prepared
        or row["control_arm"] != name
        or row["control_readout"] != expected
        or row["focus"]
        != focus_rows(
            row["pairs"],
            row["scores"],
            source.ids,
            source.marks["before"]["target_position"],
        )
    ):
        raise ValueError(f"{arm} has inconsistent operands, control or scores")


def inputs(source, dev):
    readers = {
        "fp8": SafetensorsReader(source.models["fp8"]),
        "int8": Int8Reader(source.models["int8"]),
    }
    if readers["int8"].preflight() != source.comparison["scale_counts"]:
        raise ValueError("INT8 scale coverage differs from the archive")
    hidden = checked_tensor(*source.operands["attn0.pt"]).to(dev)
    if (
        hidden.shape != (len(source.ids), readers["fp8"].config["hidden_size"])
        or hidden.dtype != torch.bfloat16
    ):
        raise ValueError("Expected the archived full-sequence BF16 L35 attn0 output")
    return readers, hidden


def int8_suffix_scorer(source, dev, reader, hidden_shape):
    topk = checked_tensor(*source.operands["attn0_topk.pt"])
    dense = checked_tensor(*source.operands["int8_dense1.pt"]).to(dev)
    moe = checked_tensor(*source.operands["int8_moe_with_identity.pt"]).to(dev)
    if any(x.shape != hidden_shape or x.dtype != torch.bfloat16 for x in (dense, moe)):
        raise ValueError("Wrong shape or dtype for fixed INT8 merge terms")
    tokens = torch.tensor(source.ids, dtype=torch.int32)

    def stream(fmt, start, end, boundary, **kwargs):
        if fmt != "int8":
            raise ValueError(
                "All paths after the dense0 cut must use the INT8 checkpoint"
            )
        run_streaming_38layer(
            source.models[fmt],
            dev,
            tokens,
            start,
            end,
            1,
            source.comparison["expert_chunk"],
            None,
            initial_hidden=boundary,
            int8_reader=reader,
            **kwargs,
        )

    def score_cut(cut):
        return score(cut, topk, dense, moe, source, stream)

    return score_cut


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--residual-report", required=True, type=Path)
    cli.add_argument("--run-dir", required=True, type=Path)
    cli.add_argument("--device", type=int, default=0)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--arm", choices=tuple(ARM_STAGES))
    args = cli.parse_args()
    run, arm = args.run_dir, args.arm
    source = sources(args.residual_report.resolve(strict=True))
    flag = "SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8"
    setting = source.identity["requant_block_fp8"]
    if os.environ.setdefault(flag, setting) != setting:
        raise ValueError("FP8 requant setting differs from the archive")
    run.mkdir(exist_ok=True)
    manifest = run / "meta.json"
    result = run / f"arm_{arm}.json"
    if manifest.exists():
        saved = read_json(manifest)
        if any(saved[k] != v for k, v in source.identity.items()):
            raise ValueError("Prepared dense0 paths belong to another residual archive")
        if args.prepare:
            for path, expected in source.operands.values():
                if file_sha(path) != expected:
                    raise ValueError(f"Archived operand changed: {path}")
            print("REUSED", manifest, flush=True)
            return
        if arm not in active_specs(saved):
            raise ValueError(f"{arm} is redundant for identical RMSNorm outputs")
        prepared_sha = file_sha(manifest)
        if result.exists():
            validate_case(read_json(result), arm, prepared_sha, source)
            print("REUSED", result, flush=True)
            return
    elif not args.prepare:
        raise ValueError("Run --prepare before scoring")

    import sgl_kernel_npu  # noqa: F401 - register CANN vendor before device initialization
    import torch_npu  # noqa: F401

    dev = torch.device(f"npu:{args.device}")
    torch.npu.set_device(dev)
    readers, hidden = inputs(source, dev)
    normalized, norm = norm_observations(hidden, readers)
    projections = projection_metadata(readers)
    if args.prepare:
        save(
            run,
            manifest.name,
            {**source.identity, "norm": norm, "projections": projections},
        )
        print("DENSE_NORM", json.dumps(norm), flush=True)
        return
    if norm != saved["norm"] or projections != saved["projections"]:
        raise ValueError(
            f"{arm}: full-sequence RMSNorm or projection operands changed since prepare"
        )
    score_cut = int8_suffix_scorer(source, dev, readers["int8"], hidden.shape)

    control = CONTROL.get(arm)
    control_readout = None
    if control is not None:
        fmt = "fp8" if control == FP8_ENDPOINT else "int8"
        native = dense_cut(hidden, normalized, readers, (fmt, fmt, fmt))
        if fmt == "fp8" and not torch.equal(
            native, checked_tensor(*source.operands["dense0.pt"])
        ):
            raise ValueError(
                "FP8 dense0 reconstruction differs from the archived full-sequence cut"
            )
    mixed = dense_cut(hidden, normalized, readers, ARM_STAGES[arm])
    del hidden, normalized

    if control is not None:
        control_readout = score_cut(native)
        if control_readout != source.endpoints[control]:
            raise ValueError(
                f"{arm}: {control} differs from archived 96 scores or three fixed pairs"
            )
        print("VERIFIED", control, "96 scores and 3 pairs", flush=True)
        del native
    readout = score_cut(mixed)
    focus = focus_rows(
        readout["pairs"],
        readout["scores"],
        source.ids,
        source.marks["before"]["target_position"],
    )
    row = {
        "arm": arm,
        "stages": list(ARM_STAGES[arm]),
        "device": args.device,
        "prepared_sha256": prepared_sha,
        "control_arm": control,
        "control_readout": control_readout,
        **readout,
        "focus": focus,
    }
    validate_case(row, arm, prepared_sha, source)
    save(run, result.name, row)
    print("SCORED", arm, result, flush=True)


if __name__ == "__main__":
    main()
