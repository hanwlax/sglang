"""Replay L2 dense1 gate/up with fixed FP8 weights and archived prefill inputs."""

import argparse
import json
import math
from pathlib import Path

import activation_slices as slices
import torch
from gpqa_l0_dense_wide import operand
from gpqa_long_prefill import digest, publish
from gpqa_o_proj_reference import BLOCK, activation_reference
from gpqa_route_detail import checked, rms
from gpqa_router_upstream import projection
from safetensors import safe_open


def project(model, files, name, inputs, rows):
    # Stream one output block at a time. Weight and scale may live in different files.
    prefix = f"model.layers.2.mlps.1.{name}_proj"
    wkey, skey = prefix + ".weight", prefix + ".weight_scale_inv"
    columns = inputs.shape[1]
    with (
        safe_open(
            model / files.get(wkey, "model.safetensors"), framework="pt", device="cpu"
        ) as wf,
        safe_open(
            model / files.get(skey, "model.safetensors"), framework="pt", device="cpu"
        ) as sf,
    ):
        weights = wf.get_slice(wkey)
        scales = sf.get_tensor(skey)
        if (
            weights.get_shape() != [rows, columns]
            or rows % BLOCK
            or columns % BLOCK
            or scales.shape != (rows // BLOCK, columns // BLOCK)
            or scales.dtype != torch.float32
        ):
            raise ValueError(f"{prefix}: unexpected block weight layout")
        output = []
        for b, scale in enumerate(scales):
            codes = weights[b * BLOCK : (b + 1) * BLOCK, :]
            if codes.dtype != torch.float8_e4m3fn:
                raise ValueError(f"{prefix}: expected E4M3 weight codes")
            weight = checked(codes.double() * scale.double().repeat_interleave(BLOCK))
            output.append(inputs @ weight.T)
    return torch.cat(output, dim=1)


def metrics(pred, live):
    # Four input rows: natural, intervention, quantized natural, quantized intervention.
    raw = pred[1] - pred[0]
    quant = pred[3] - pred[2]
    rounded = pred[2:].bfloat16().double()
    rounded_shift = rounded[1] - rounded[0]
    observed = live[1] - live[0]
    residual = live - rounded
    return {
        "output_channels": observed.numel(),
        "rounded_endpoint_error_rms": [rms(x) for x in residual],
        "exact_channels": (residual == 0).sum(1).tolist(),
        "live_delta_rms": rms(observed),
        "delta_error_over_live": (
            rms(observed - rounded_shift) / rms(observed) if rms(observed) else None
        ),
        "terms_along_live_delta": projection(
            {
                "linear_input": raw,
                "activation_quantization": quant - raw,
                "output_rounding": rounded_shift - quant,
                "live_minus_reference": observed - rounded_shift,
            },
            observed,
        ),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--run", type=Path, required=True, help="wide FP8 L0 order replay directory"
    )
    args = cli.parse_args()
    report = slices.read(args.run / "order_replay.json")
    wide = report["l2_dense1_wide"]
    paths = [Path(report["natural"]), Path(report["arms"]["decode_order"]["path"])]
    ids = slices.read(paths[0] / "request.json")["input_ids"]
    pos, sha = len(ids) - 1, digest(ids)
    infos = [slices.read(path / "server.json") for path in paths]
    model = Path(infos[0]["model_path"])
    if (
        str(model) != infos[1]["model_path"]
        or sha != report["prefix_sha256"]
        or ids != slices.read(paths[1] / "request.json")["input_ids"]
        or (pos, wide["position"], wide["tp"]) != (2047, 2047, 8)
        or not Path(report["decode"]).name.startswith("lcdecode-fp8-")
    ):
        raise ValueError("expected a paired full-width FP8 replay at position 2047")
    index = model / "model.safetensors.index.json"
    files = slices.read(index)["weight_map"] if index.exists() else {}
    xs, halves = [], []
    for path in paths:
        x = operand(path, "dense1.input", pos, sha)
        gu = operand(path, "mlps.1.gate_up_proj", pos, sha)
        if (
            x.shape != (8, 8192)
            or not torch.equal(x, x[:1].expand_as(x))
            or gu.shape != (8, 2 * wide["local_act_width"])
        ):
            raise ValueError("unexpected replicated input or TP gate/up layout")
        xs.append(x[0])
        halves.append(gu.chunk(2, dim=1))
    inputs = torch.stack(xs + [activation_reference(x)[0] for x in xs])
    results = {}
    for i, name in enumerate(("gate", "up")):
        live = torch.stack([pair[i].flatten() for pair in halves])
        pred = project(model, files, name, inputs, live.shape[1])
        result = metrics(pred, live)
        if not math.isclose(
            result["live_delta_rms"], wide["stages"][name]["delta_rms"], rel_tol=1e-12
        ):
            raise ValueError(f"{name}: live shift differs from the archived report")
        results[name] = result
        print("GATE_REFERENCE", name, json.dumps(result, allow_nan=False))
    dest = args.run / "gate_up_reference.json"
    publish(
        dest,
        json.dumps(
            {"model": str(model), "prefix_sha256": sha, **results},
            indent=2,
            allow_nan=False,
        )
        + "\n",
    )
    print("REPORT", dest)


if __name__ == "__main__":
    main()
