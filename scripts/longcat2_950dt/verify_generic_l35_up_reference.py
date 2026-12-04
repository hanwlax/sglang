"""CPU references for the local L35 up projections, using the live linear's operands."""

import torch

BLOCK = 128


@torch.inference_mode()
def build_reference(operands):
    """Return row-sized references. Decode one 128-output tile of the weight at a time."""
    mode = operands["mode"]
    x, w, live = (operands[key] for key in ("x", "weight", "live"))
    if any(t.device.type != "cpu" or t.ndim != 2 for t in (x, w, live)):
        raise ValueError("x, logical [N,K] weight and live output must be CPU matrices")
    rows, k = x.shape
    n = w.shape[0]
    if not min(rows, k, n) or w.shape[1] != k or live.shape != (rows, n):
        raise ValueError(
            f"incompatible x/weight/live shapes: {x.shape}, {w.shape}, {live.shape}"
        )
    if x.dtype != torch.bfloat16 or live.dtype != torch.bfloat16:
        raise ValueError(
            "L35 matched-input replay requires original BF16 x and up output"
        )
    x64 = x.double()
    if mode == "floating":
        if not w.is_floating_point():
            raise ValueError("floating path requires its effective floating weight")
        quant_x = x.to(w.dtype).double()
    elif mode in ("block_fp8", "per_token_int8"):
        codes, sx, sw = (operands[key] for key in ("codes", "x_scale", "weight_scale"))
        if (
            any(t.device.type != "cpu" for t in (codes, sx, sw))
            or codes.shape != x.shape
        ):
            raise ValueError(
                "captured input codes and scales must be CPU tensors matching the input layout"
            )
        if not sx.is_floating_point() or not sw.is_floating_point():
            raise ValueError("input and weight scales must be floating")
        if not all(
            torch.isfinite(scale).all() and (scale >= 0).all() for scale in (sx, sw)
        ):
            raise ValueError(
                "captured dequantization scales must be finite and nonnegative"
            )
        if mode == "block_fp8":
            kb, nb = (k + BLOCK - 1) // BLOCK, (n + BLOCK - 1) // BLOCK
            if w.dtype != torch.float8_e4m3fn or codes.dtype != w.dtype:
                raise ValueError("block_fp8 expects E4M3FN codes for x and W")
            if sx.shape != (rows, kb) or sw.shape != (nb, kb):
                raise ValueError(
                    f"expected x_scale [{rows},{kb}] and W_scale [{nb},{kb}], got {sx.shape}, {sw.shape}"
                )
            quant_x = (
                codes.double() * sx.double().repeat_interleave(BLOCK, dim=1)[:, :k]
            )
        else:
            if w.dtype != torch.int8 or codes.dtype != torch.int8:
                raise ValueError("per_token_int8 expects signed int8 codes for x and W")
            if sx.numel() != rows or sw.numel() != n:
                raise ValueError(
                    "expected one activation scale per row and one weight scale per output"
                )
            quant_x = codes.double() * sx.reshape(rows, 1).double()
    else:
        raise ValueError(f"unsupported linear path {mode!r}")

    linear = torch.empty((rows, n), dtype=torch.float64)
    native = torch.empty_like(linear)
    for start in range(0, n, BLOCK):
        chunk = slice(start, start + BLOCK)
        weight = w[chunk].double()
        if mode == "block_fp8":
            weight *= sw[start // BLOCK].double().repeat_interleave(BLOCK)[:k]
        elif mode == "per_token_int8":
            weight *= sw.reshape(n, 1)[chunk].double()
        linear[:, chunk] = x64 @ weight.T
        native[:, chunk] = quant_x @ weight.T
    rounded = native.to(live.dtype)
    if not all(torch.isfinite(t).all() for t in (linear, native, rounded, live)):
        raise ValueError(
            "non-finite linear reference, native-operand reference or observed output"
        )
    return {
        "mode": mode,
        "x": x,
        "linear": linear,
        "native": native,
        "rounded": rounded,
        "live": live,
    }


def _rms(tensor):
    return tensor.double().square().mean().sqrt().item()


def _each_row(positions, rows, measure):
    if len(positions) != rows or len(set(positions)) != rows:
        raise ValueError("one distinct target position is required per captured row")
    return {
        "by_position": {
            str(pos): {"input_position": pos - 1, **measure(i)}
            for i, pos in enumerate(positions)
        },
        "pooled": measure(slice(None)),
    }


def reference_metrics(ref, positions):
    def measure(row):
        live, rounded = ref["live"][row], ref["rounded"][row]
        err = live.double() - rounded.double()
        signal = _rms(live)
        metrics = {
            "elements": live.numel(),
            "exact_values": (live == rounded).sum().item(),
            "rms_live_minus_reference": _rms(err),
            "max_abs_live_minus_reference": err.abs().max().item(),
            "error_rms_over_live_rms": _rms(err) / signal if signal else None,
        }

        def ordered(value):
            bits = value.contiguous().view(torch.int16).int()
            return torch.where(bits < 0, -(bits & 0x7FFF), bits)

        steps = (ordered(live) - ordered(rounded)).abs()
        metrics["more_than_one_output_ulp_step"] = (steps > 1).sum().item()
        metrics["max_output_ulp_steps"] = steps.max().item()
        if live.ndim == 1 and metrics["max_abs_live_minus_reference"] > 0:
            channel = int(err.abs().argmax())
            metrics["worst_abs_error_channel"] = {
                "output_channel": channel,
                "live": live[channel].item(),
                "native_unrounded": ref["native"][row, channel].item(),
                "reference_rounded": rounded[channel].item(),
                "output_ulp_steps": steps[channel].item(),
            }
        return metrics

    return {"mode": ref["mode"], **_each_row(positions, ref["x"].shape[0], measure)}


def compare_references(fp8_ref, int8_ref, positions):
    x1, x2 = fp8_ref["x"], int8_ref["x"]
    if x1.dtype != x2.dtype or not torch.equal(x1, x2):
        raise ValueError(
            "the two linear paths require identical unquantized input rows"
        )
    live1, live2 = fp8_ref["live"], int8_ref["live"]
    if live1.shape != live2.shape:
        raise ValueError("the two up projection outputs must have the same shape")
    observed = live1.double() - live2.double()
    linear = fp8_ref["linear"] - int8_ref["linear"]
    native = fp8_ref["native"] - int8_ref["native"]
    rounded = fp8_ref["rounded"].double() - int8_ref["rounded"].double()
    terms = {
        "effective_weight_at_shared_input": linear,
        "input_quantization_at_own_weight": native - linear,
        "output_rounding": rounded - native,
        "live_minus_rounded_reference": observed - rounded,
    }

    def measure(row):
        shift = observed[row]
        denom = shift.square().sum().item()
        rms_shift = _rms(shift)
        return {
            "elements": shift.numel(),
            "live_fp8_minus_int8_rms": rms_shift,
            "terms": {
                name: {
                    "rms": _rms(value[row]),
                    "projection_along_live_delta": (value[row] * shift).sum().item()
                    / denom
                    if denom
                    else None,
                }
                for name, value in terms.items()
            },
            "residual_rms_over_live_delta_rms": _rms(
                terms["live_minus_rounded_reference"][row]
            )
            / rms_shift
            if rms_shift
            else None,
            "closure_max_abs": (sum(value[row] for value in terms.values()) - shift)
            .abs()
            .max()
            .item(),
        }

    return {
        "direction": "FP8 checkpoint minus INT8 checkpoint, local up outputs",
        "modes": [fp8_ref["mode"], int8_ref["mode"]],
        **_each_row(positions, observed.shape[0], measure),
    }
