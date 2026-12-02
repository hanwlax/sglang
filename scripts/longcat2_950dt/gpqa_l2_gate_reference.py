"""Replay L2 dense1 gate/up with fixed checkpoint weights and archived prefill inputs."""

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


def per_token_int8(xs):
    step = xs.float().abs().amax(dim=1, keepdim=True) / 127
    codes = (xs.float() / torch.where(step == 0, 1.0, step)).round().clamp(-127, 127)
    return codes.double() * step.double()


def project_int8_checkpoint(model, files, name, xs, rows, cross=False):
    prefix = f"model.layers.2.mlps.1.{name}_proj"
    wkey, skey = prefix + ".weight", prefix + ".weight_scale"
    with safe_open(
        model / files.get(wkey, "model.safetensors"), framework="pt", device="cpu"
    ) as wf:
        weights = wf.get_slice(wkey)
        if weights.get_shape() != [rows, xs.shape[1]]:
            raise ValueError(f"{wkey}: unexpected weight shape")
        keys = files.keys() if files else wf.keys()
        dtype = weights[:1].dtype
        scale = None
        if dtype == torch.int8:
            if skey not in keys or any(
                prefix + suffix in keys
                for suffix in (
                    ".input_scale",
                    ".weight_zero_point",
                    ".input_zero_point",
                    ".bias",
                )
            ):
                raise ValueError(
                    f"{prefix}: expected symmetric dynamic W8A8 without bias"
                )
            with safe_open(
                model / files.get(skey, "model.safetensors"),
                framework="pt",
                device="cpu",
            ) as sf:
                scale = sf.get_tensor(skey)
            if scale.shape not in ((rows,), (rows, 1)) or not scale.is_floating_point():
                raise ValueError(
                    f"{skey}: expected one floating-point scale per output"
                )
            scale = checked(scale.double()).reshape(rows, 1)
            if (scale <= 0).any():
                raise ValueError(f"{skey}: invalid scale")
            quantized = per_token_int8(xs)
            scheme = "per_token_int8_input_per_channel_int8_weight_cpu_reference"
        elif dtype in (torch.bfloat16, torch.float16) and not any(
            prefix + suffix in keys
            for suffix in (".weight_scale", ".weight_scale_inv", ".bias")
        ):
            quantized = xs
            scheme = f"floating_weight_{dtype}_unquantized_input_reference"
        else:
            raise ValueError(f"{prefix}: unsupported checkpoint layout ({dtype})")
        pairs = [xs, quantized]
        if cross:
            if dtype != torch.int8:
                raise ValueError(
                    f"{prefix}: quantizer comparison requires INT8 weights"
                )
            pairs.append(torch.stack([activation_reference(x)[0] for x in xs]))
        inputs = torch.cat(pairs)
        output = []
        for start in range(0, rows, BLOCK):
            weight = weights[start : start + BLOCK].double()
            if scale is not None:
                weight *= scale[start : start + BLOCK]
            output.append(inputs @ checked(weight).T)
        return torch.cat(output, dim=1), scheme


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


def compare_quantizers(pred, label, live):
    raw = pred[1] - pred[0]
    linear_rms = rms(raw)
    if not linear_rms:
        raise ValueError("zero linear input shift in quantizer comparison")
    result = {
        "linear_input_rms": linear_rms,
        "observed_shift_rms": rms(live[1] - live[0]),
    }
    other = "int8" if label == "fp8" else "fp8"
    for method, endpoints in zip((label, other), pred[2:].split(2), strict=True):
        shift = endpoints[1] - endpoints[0]
        rounded = endpoints.bfloat16().double()
        rounded_shift = rounded[1] - rounded[0]
        result[method] = {
            "quantization_excess_over_linear": rms(shift - raw) / linear_rms,
            "rounded_shift_rms": rms(rounded_shift),
        }
        if method == label:
            result["same_format_control"] = {
                "exact_endpoint_channels": (live == rounded).sum(1).tolist(),
                "delta_error_over_live": rms(live[1] - live[0] - rounded_shift)
                / result["observed_shift_rms"]
                if result["observed_shift_rms"]
                else None,
            }
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--run",
        type=Path,
        required=True,
        help="wide INT8 or FP8 L0 order replay directory",
    )
    cli.add_argument(
        "--cross-quantizers",
        action="store_true",
        help="compare CPU activation quantizers on identical input rows and weights",
    )
    args = cli.parse_args()
    report = slices.read(args.run / "order_replay.json")
    wide = report["l2_dense1_wide"]
    paths = [Path(report["natural"]), Path(report["arms"]["decode_order"]["path"])]
    ids = slices.read(paths[0] / "request.json")["input_ids"]
    pos, sha = len(ids) - 1, digest(ids)
    infos = [slices.read(path / "server.json") for path in paths]
    model = Path(infos[0]["model_path"])
    decode_parts = Path(report["decode"]).name.split("-", 2)
    if (
        len(decode_parts) != 3
        or decode_parts[0] != "lcdecode"
        or decode_parts[1] not in ("fp8", "int8")
    ):
        raise ValueError("unexpected decode archive name")
    label = decode_parts[1]
    if (
        str(model) != infos[1]["model_path"]
        or sha != report["prefix_sha256"]
        or ids != slices.read(paths[1] / "request.json")["input_ids"]
        or (pos, wide["position"], wide["tp"]) != (2047, 2047, 8)
    ):
        raise ValueError("expected a paired full-width replay at position 2047")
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
    inputs = (
        torch.stack(xs + [activation_reference(x)[0] for x in xs])
        if label == "fp8"
        else torch.stack(xs)
    )
    if args.cross_quantizers and label == "fp8":
        inputs = torch.cat([inputs, per_token_int8(inputs[:2])])
    results = {}
    for i, name in enumerate(("gate", "up")):
        live = torch.stack([pair[i].flatten() for pair in halves])
        if label == "fp8":
            pred = project(model, files, name, inputs, live.shape[1])
        else:
            pred, scheme = project_int8_checkpoint(
                model, files, name, inputs, live.shape[1], cross=args.cross_quantizers
            )
        result = metrics(pred[:4], live)
        if label == "int8":
            result["reference_scheme"] = scheme
        if not math.isclose(
            result["live_delta_rms"], wide["stages"][name]["delta_rms"], rel_tol=1e-12
        ):
            raise ValueError(f"{name}: live shift differs from the archived report")
        if args.cross_quantizers:
            result = compare_quantizers(pred, label, live)
        results[name] = result
        heading = "QUANTIZER_CROSS" if args.cross_quantizers else "GATE_REFERENCE"
        print(heading, name, json.dumps(result, allow_nan=False))
    dest = args.run / (
        "gate_up_quantizer_cross.json"
        if args.cross_quantizers
        else "gate_up_reference.json"
    )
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
