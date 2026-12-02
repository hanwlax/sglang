"""Ascend arch35 G-B FP8 GEMMs with checkpoint-format FP32 block scales.

Weights remain in [N, K] (or [E, N, K]) checkpoint layout. Only transpose
views are passed to CANN; neither weights nor scales are requantized to MX.
The TP deployment path requires nonempty activation batches; individual expert
groups may be empty.
"""

import os
from contextvars import ContextVar

import torch

# Set only while the diagnostic forward is active. Match the actual weight
# object so other projections sharing this implementation are never sampled.
_CAPTURE_NATIVE = os.environ.get("LONGCAT_CAPTURE_DENSE1_MATCH") in (
    "o_proj_tp2_native",
    "o_proj_tp8_operands",
)
QUANT_ROW_CAPTURE = ContextVar("npu_block_fp8_quant_row", default=None)


_CAPTURE_L0_ORDER = os.environ.get("LONGCAT_CAPTURE_DENSE1_MATCH") == "l0_order"
GATE_GEMM_CAPTURE = ContextVar("npu_block_fp8_gate_gemm", default=None)


def _quantize_input(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.npu.npu_dynamic_block_quant(
        x, dst_type=torch.float8_e4m3fn, row_block_size=1, col_block_size=128
    )


def npu_w8a8_block_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """BF16/FP16 input, 128x128 FP8 weights, and FP32 block scales."""
    output_dtype = input.dtype
    output_shape = (*input.shape[:-1], weight.shape[0])
    x = input.reshape(-1, input.shape[-1]).contiguous()
    qx, x_scale = _quantize_input(x)
    capture = QUANT_ROW_CAPTURE.get() if _CAPTURE_NATIVE else None
    if capture is not None and capture[0] is weight:
        capture[1](qx, x_scale)
    output = torch.ops.npu.npu_quant_matmul(
        qx,
        weight.t(),
        scale=weight_scale.t(),
        pertoken_scale=x_scale,
        output_dtype=output_dtype,
        group_sizes=[1, 128, 128],
    )
    # CANN's FP8 G-B mode does not accept bias. Add it after the GEMM.
    if bias is not None:
        output = output + bias.to(output_dtype)
    if _CAPTURE_L0_ORDER:
        gate = GATE_GEMM_CAPTURE.get()
        if gate is not None and gate[0] is weight:
            gate[1](x, qx, x_scale, weight, weight_scale, bias, output)
    return output.reshape(output_shape)


def npu_w8a8_block_fp8_grouped_matmul(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """BF16/FP16 grouped input, [E, N, K] FP8 weights, and FP32 scales."""
    qx, x_scale = _quantize_input(input.contiguous())
    # G-B mode is inferred from the FP32 [E, K/128, N/128] weight scale
    # and [M, K/128] input scale; GMM has no group_sizes parameter.
    return torch.ops.npu.npu_grouped_matmul(
        x=[qx],
        weight=[weight.transpose(-1, -2)],
        scale=[weight_scale.transpose(-1, -2)],
        per_token_scale=[x_scale],
        group_list=group_list,
        group_list_type=group_list_type,
        group_type=0,
        split_item=2,
        output_dtype=output_dtype,
    )[0]
