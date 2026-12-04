"""Observe the operands consumed by the streamed L35 dense0 up projection."""

from unittest.mock import patch

import torch
import torch.nn.functional as F
from verify_38layer_stream import dense_projection
from verify_generic_l35_dense import MLP


def _cpu_rows(tensor, rows):
    # Select after native execution. Slicing also works for FP8 without requiring
    # a device-side gather or running the matmul with a different batch shape.
    chunks = [tensor[i : i + 1].detach().cpu().contiguous() for i in rows]
    return torch.cat([row.view(torch.uint8) for row in chunks]).view(tensor.dtype)


def _same_bits(left, right):
    return (
        left.shape == right.shape
        and left.dtype == right.dtype
        and torch.equal(
            left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)
        )
    )


@torch.no_grad()
def capture_up(reader, normalized_input, row_indices, *, int8):
    """Return selected CPU input/output rows and the effective logical [N,K] weight.

    The caller owns a single worker process per device. Intercept one Python call
    in the normal projection, then replay the same operator with the exact same
    arguments and check all output bytes. Keep only focus rows for CPU arithmetic.
    """
    rows = list(row_indices)
    if normalized_input.ndim != 2 or not rows or len(set(rows)) != len(rows):
        raise ValueError("Expected a full 2D history and distinct predictor rows")
    m, k = normalized_input.shape
    if min(rows) < 0 or max(rows) >= m:
        raise ValueError(f"Predictor row outside the {m}-row normalized history")
    prefix = MLP + ".up_proj"
    if int8:
        stored_weight, stored_scale = reader.operands(prefix)
    else:
        stored_weight = reader.get_raw(prefix + ".weight")
        scale_key = prefix + ".weight_scale_inv"
        stored_scale = reader.get_raw(scale_key) if reader.has(scale_key) else None

    if stored_scale is None:
        owner, name = F, "linear"
    else:
        owner, name = torch.ops.npu, "npu_quant_matmul"
    native = getattr(owner, name)
    calls = []

    def observe(*args, **kwargs):
        calls.append((args, kwargs))
        return native(*args, **kwargs)

    with patch.object(owner, name, observe):
        live = dense_projection(normalized_input, reader, prefix, int8=int8)
    if len(calls) != 1 or live.shape != (m, stored_weight.shape[0]):
        raise ValueError(f"Expected one full {prefix} {name} call and its [M,N] output")
    args, kwargs = calls.pop()
    if not _same_bits(live, native(*args, **kwargs)):
        raise ValueError(
            f"{prefix}: replay of the captured call disagrees with live output"
        )
    operand, native_weight = args[:2]
    if operand.shape != (m, k) or operand.device != normalized_input.device:
        raise ValueError(
            "The captured input shape or device differs from the full history"
        )

    x = _cpu_rows(normalized_input, rows)
    codes = x_scale = weight_scale = group_sizes = None
    weight_format = None
    if stored_scale is None:
        mode = "floating"
        if (
            len(args) != 2
            or kwargs
            or not _same_bits(_cpu_rows(operand, rows), x.to(operand.dtype))
        ):
            raise ValueError(
                "Expected bias-free floating up projection on the shared input"
            )
        weight = native_weight.detach().cpu().contiguous()
    else:
        if len(args) == 3 and "scale" not in kwargs:
            scale = args[2]
        elif len(args) == 2 and "scale" in kwargs:
            scale = kwargs["scale"]
        else:
            raise ValueError("Expected exactly one native weight scale")
        if kwargs.keys() - {"scale", "pertoken_scale", "output_dtype", "group_sizes"}:
            raise ValueError("Unrecognized npu_quant_matmul arguments")
        sx = kwargs["pertoken_scale"]
        if kwargs["output_dtype"] != live.dtype or native_weight.shape != (
            k,
            live.size(1),
        ):
            raise ValueError("Unexpected native output dtype or weight orientation")
        if int8:
            mode = "per_token_int8"
            if (
                operand.dtype != torch.int8
                or sx.shape != (m,)
                or "group_sizes" in kwargs
            ):
                raise ValueError("Expected one INT8 activation scale per token")
            if native_weight.device.type == "npu":
                import torch_npu

                weight_format = int(torch_npu.get_npu_format(native_weight))
                if weight_format not in (0, 2):
                    # Unpack only for export, after the native replay used its original layout.
                    native_weight = torch.ops.npu.npu_format_cast(native_weight, 2)
            weight = native_weight.detach().cpu().T.contiguous()
            weight_scale = scale.detach().cpu().contiguous()
        else:
            mode = "block_fp8"
            group_sizes = list(kwargs["group_sizes"])
            if (
                operand.dtype != torch.float8_e4m3fn
                or group_sizes != [1, 128, 128]
                or sx.shape != (m, (k + 127) // 128)
            ):
                raise ValueError(
                    "Expected native FP8 activation blocks [1,128] and weight blocks [128,128]"
                )
            # Undo the transpose views used by the native FP8 call before transfer.
            weight = native_weight.T.detach().cpu().contiguous()
            weight_scale = scale.T.detach().cpu().contiguous()
        if not _same_bits(weight_scale, stored_scale.to(weight_scale.dtype)):
            raise ValueError("Captured weight scale differs from the checkpoint")
        codes, x_scale = _cpu_rows(operand, rows), _cpu_rows(sx, rows)

    if not _same_bits(weight, stored_weight.to(weight.dtype)):
        raise ValueError(
            "Captured effective weight differs from the checkpoint after its native cast"
        )
    return {
        "mode": mode,
        "x": x,
        "codes": codes,
        "x_scale": x_scale,
        "weight": weight,
        "weight_scale": weight_scale,
        "live": _cpu_rows(live, rows),
        "metadata": {
            "operator": name,
            "projection": prefix,
            "predictor_rows": rows,
            "input_shape": list(normalized_input.shape),
            "output_shape": list(live.shape),
            "input_dtype_at_matmul": str(operand.dtype),
            "weight_dtype_at_matmul": str(weight.dtype),
            "output_dtype": str(live.dtype),
            "group_sizes": group_sizes,
            "activation_scale_shape": list(sx.shape) if x_scale is not None else None,
            "activation_scale_dtype": str(x_scale.dtype)
            if x_scale is not None
            else None,
            "logical_weight_scale_shape": list(weight_scale.shape)
            if weight_scale is not None
            else None,
            "weight_scale_dtype": str(weight_scale.dtype)
            if weight_scale is not None
            else None,
            "int8_weight_acl_format": weight_format,
            "full_replay_equal": True,
        },
    }
