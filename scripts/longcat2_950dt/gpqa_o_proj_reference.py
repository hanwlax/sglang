"""Replay the two archived TP6 input rows against the checkpoint O projection on CPU."""

import argparse
import json
from pathlib import Path

import torch
from gpqa_long_prefill import digest, publish
from gpqa_route_detail import checked, rms
from gpqa_router_upstream import projection
from safetensors import safe_open

PREFIX = "model.layers.0.self_attn.1.o_proj"
BLOCK = 128


def weight_shard(model, tp=6):
    index = model / "model.safetensors.index.json"
    files = json.loads(index.read_text())["weight_map"] if index.exists() else None
    values = []
    for suffix, width, dtype in (
        ("weight", 8192, torch.float8_e4m3fn),
        ("weight_scale_inv", 64, torch.float32),
    ):
        key = f"{PREFIX}.{suffix}"
        file = model / (files[key] if files is not None else "model.safetensors")
        with safe_open(file, framework="pt", device="cpu") as f:
            data = f.get_slice(key)
            if data.get_shape() != [width, width]:
                raise ValueError(f"unexpected checkpoint shape for {key}")
            local = width // 8
            value = data[:, tp * local : (tp + 1) * local]
            if value.dtype != dtype:
                raise ValueError(
                    f"unexpected checkpoint dtype for {key}: {value.dtype}"
                )
            values.append(value.double())
    codes, scale = values
    return checked(
        codes * scale.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    )


def activation_reference(x, scale=None):
    # Candidate for the native 1x128 dynamic block path. Validate numerically
    # against both live endpoints before interpreting differences.
    blocks = x.float().reshape(-1, BLOCK)
    if scale is None:
        scale = (
            blocks.abs().amax(1, keepdim=True) / torch.finfo(torch.float8_e4m3fn).max
        )
    codes = (blocks / torch.where(scale == 0, 1.0, scale)).clamp(-448, 448)
    codes = codes.to(torch.float8_e4m3fn).float()
    return (codes.double() * scale.double()).flatten(), codes, scale


def scale_counterfactual(w, p, d, scales, quant, raw, observed):
    # First subscript is the input endpoint, second is the source of the scale.
    pp, dd = quant
    pd = w @ activation_reference(p, scales[1])[0]
    dp = w @ activation_reference(d, scales[0])[0]
    target = dd - pp - raw
    # Remove W*(d-p) once in each order to isolate the quantization excess.
    orders = {
        "input_first": {"fixed_scale_excess": dp - pp - raw, "scale_switch": dd - dp},
        "scale_first": {"fixed_scale_excess": dd - pd - raw, "scale_switch": pd - pp},
    }
    symmetric = {
        k: (orders["input_first"][k] + orders["scale_first"][k]) * 0.5
        for k in orders["input_first"]
    }

    # A frozen scale can clip values when the other endpoint's block maximum grows.
    def outside(x, scale):
        blocks = x.float().reshape(-1, BLOCK)
        ratio = blocks.abs() / torch.where(scale == 0, 1.0, scale)
        return int(((ratio > 448) | ((scale == 0) & (blocks != 0))).sum())

    return {
        "terms_along_live_delta": projection(symmetric, observed),
        "terms_along_quantization_excess": projection(symmetric, target),
        "orders_along_live_delta": {
            k: projection(terms, observed) for k, terms in orders.items()
        },
        "interaction_rms": rms((dd - pd) - (dp - pp)),
        "closure_rms": rms(sum(symmetric.values()) - target),
        "scale_prefill": scales[0].flatten().tolist(),
        "scale_decode": scales[1].flatten().tolist(),
        "outside_prefill_scale_at_decode": outside(d, scales[0]),
        "outside_decode_scale_at_prefill": outside(p, scales[1]),
    }


def analyze(w, p, d, *, split_scale=False):
    linear, quant, rounded, live = [], [], [], []
    codes, scales, endpoints = [], [], {}
    for label, row in (("prefill", p), ("decode", d)):
        x, y = row["input"], row["output"]
        qx, code, scale = activation_reference(checked(x))
        linear.append(w @ x.double())
        quant.append(w @ qx)
        rounded.append(quant[-1].to(y.dtype).double())
        live.append(checked(y).double())
        codes.append(code)
        scales.append(scale)
        endpoints[label] = {
            "linear_error_rms": rms(linear[-1] - live[-1]),
            "rounded_reference_error_rms": rms(rounded[-1] - live[-1]),
            "exact_output_channels": int((rounded[-1] == live[-1]).sum()),
        }
    raw, q, cast, observed = (b - a for a, b in (linear, quant, rounded, live))
    result = {
        "endpoints": endpoints,
        "changed_codes_per_block": (codes[0] != codes[1]).sum(1).tolist(),
        "changed_scales": int((scales[0] != scales[1]).sum()),
        "observed_delta_rms": rms(observed),
        "terms": projection(
            {
                "linear_input": raw,
                "activation_quantization": q - raw,
                "output_rounding": cast - q,
                "live_minus_reference": observed - cast,
            },
            observed,
        ),
    }
    if split_scale:
        result["scale_split"] = scale_counterfactual(
            w, p["input"], d["input"], scales, quant, raw, observed
        )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument(
        "--split-scale",
        action="store_true",
        help="Replay both fixed-scale counterfactuals",
    )
    args = cli.parse_args()
    run = args.run
    match = json.loads((run / "attn1_o_proj_match.json").read_text())
    pre, dec = Path(match["prefill"]["natural"]), Path(match["decode"])
    p = torch.load(pre / "attn1_o_proj.pt", map_location="cpu", weights_only=True)
    replay = torch.load(dec / "decode_TP6.pt", map_location="cpu", weights_only=True)
    d = replay["attn1_o_proj"]
    ids = json.loads((pre / "request.json").read_text())["input_ids"]
    before = json.loads((dec / "request.json").read_text())["input_ids"]
    if (
        match["stage"] != "L0_self_attn.1.o_proj"
        or len(ids) != 4096
        or digest(ids) != p["input_hash"]
        or p["input_hash"] != match["prefix_sha256"]
        or before + [replay["token"]] != ids
        or (replay["position"], replay["token"], replay["graph_bs"], replay["tp"])
        != (4095, 444, 8, 6)
        or p["pid"] != d["pid"]
    ):
        raise ValueError("wrong capture identity")
    for row in (p, d):
        if (
            row["tp"] != 6
            or row["input"].shape != (1024,)
            or row["output"].shape != (8192,)
            or row["method"] != "Fp8LinearMethod"
            or row["weight_dtype"] != "torch.float8_e4m3fn"
        ):
            raise ValueError("unexpected projection record")
    result = analyze(
        weight_shard(Path(match["model"])), p, d, split_scale=args.split_scale
    )
    if result["observed_delta_rms"] != match["full"]["natural_delta_rms"]:
        raise ValueError("live output delta differs from the match report")
    result.update(model=match["model"], prefix_sha256=match["prefix_sha256"], tp=6)
    print("REFERENCE", json.dumps(result, allow_nan=False))
    out = run / (
        "o_proj_scale_split.json" if args.split_scale else "o_proj_reference.json"
    )
    publish(out, json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("REPORT", out)


if __name__ == "__main__":
    main()
