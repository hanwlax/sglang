"""Build the all-token L35 up-projection weight term validated by the native audit."""

import math
from time import monotonic

import torch
from verify_generic_l35_dense import MLP, digest
from verify_generic_l35_up_reference import BLOCK


def _effective_weight(reader, fmt, audit, mode):
    """Locate checkpoint codes and restore the casts witnessed at the live matmul."""
    name = MLP + ".up_proj"
    if fmt == "int8":
        weight, scale = reader.operands(name)
    else:
        weight = reader.get_raw(name + ".weight")
        key = name + ".weight_scale_inv"
        scale = reader.get_raw(key) if reader.has(key) else None

    checkpoint = audit["checkpoint_up_proj"]
    for label, operand in (("weight", weight), ("scale", scale)):
        observed = (
            (list(operand.shape), str(operand.dtype), digest(operand))
            if operand is not None
            else (None, None, None)
        )
        if observed != tuple(
            checkpoint[f"{label}_{k}"] for k in ("shape", "dtype", "sha256")
        ):
            raise ValueError(
                f"{fmt}: {name} {label} differs from the audited checkpoint"
            )
    meta = audit["metadata"]
    if weight.ndim != 2 or weight.device.type != "cpu":
        raise ValueError(f"{fmt}: expected the logical [N,K] checkpoint weight on CPU")
    n, k = weight.shape
    if scale is None:
        if mode != "floating" or not weight.is_floating_point():
            raise ValueError(f"{fmt}: floating path disagrees with quantization audit")
        if fmt == "int8":
            weight = weight.to(torch.bfloat16)
    elif mode == "block_fp8" and fmt == "fp8":
        if weight.dtype != torch.float8_e4m3fn or scale.shape != (
            (n + BLOCK - 1) // BLOCK,
            (k + BLOCK - 1) // BLOCK,
        ):
            raise ValueError(
                "Expected FP8 [N,K] codes and [ceil(N/128),ceil(K/128)] scales"
            )
    elif mode == "per_token_int8" and fmt == "int8":
        if weight.dtype != torch.int8 or scale.numel() != n:
            raise ValueError(
                "Expected signed INT8 weight and one multiplier per output"
            )
        scale = scale.reshape(-1).float()
    else:
        raise ValueError(f"{fmt}: checkpoint disagrees with audited mode {mode}")
    if str(weight.dtype) != meta["weight_dtype_at_matmul"] or (
        scale is not None and str(scale.dtype) != meta["weight_scale_dtype"]
    ):
        raise ValueError(
            f"{fmt}: effective weight or multiplier dtype differs from audit"
        )
    return weight, scale


def _decode_tile(operands, mode, start, stop):
    weight, scale = operands
    tile = weight[start:stop].to(torch.float64, copy=True)
    if mode == "block_fp8":
        block_scales = scale[start // BLOCK : (stop + BLOCK - 1) // BLOCK].double()
        expanded = block_scales.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
        tile *= expanded[: stop - start, : tile.size(1)]
    elif mode == "per_token_int8":
        tile *= scale[start:stop, None].double()
    return tile


@torch.inference_mode()
def build_weight_term(normalized, readers, audit_rows, audit_refs, *, threads=8):
    """Compute X(W_FP8 - W_INT8)^T once, in CPU FP64, over the entire history."""
    start_time = monotonic()
    if threads < 1 or normalized.ndim != 2 or normalized.dtype != torch.bfloat16:
        raise ValueError("Expected a positive CPU thread count and a BF16 [M,K] input")
    if min(normalized.shape) == 0:
        raise ValueError("Empty projection input")
    x = normalized.detach().cpu().contiguous()
    x_hash = digest(x)
    m, k = x.shape
    rows = audit_rows["fp8"]["input_positions"]
    if not rows or len(set(rows)) != len(rows) or min(rows) < 0 or max(rows) >= m:
        raise ValueError("Invalid audited predictor rows")
    operands, modes = {}, {}
    for fmt in ("fp8", "int8"):
        report, ref = audit_rows[fmt], audit_refs[fmt]
        if (
            report["input_positions"] != rows
            or report["norm_output_sha256"] != x_hash
            or not torch.equal(x[rows], ref["x"])
        ):
            raise ValueError(
                f"{fmt}: full input or sampled rows differ from the native audit"
            )
        modes[fmt] = ref["mode"]
        operands[fmt] = _effective_weight(readers[fmt], fmt, report, ref["mode"])
    n, features = operands["fp8"][0].shape
    if features != k or n == 0 or operands["int8"][0].shape != (n, k):
        raise ValueError(
            "Checkpoint matrices do not share the expected up-projection shape"
        )

    fp, it = (audit_refs[fmt]["linear"] for fmt in ("fp8", "int8"))
    if any(a.dtype != torch.float64 or a.shape != (len(rows), n) for a in (fp, it)):
        raise ValueError(
            "Archived linear references must cover every output channel in FP64"
        )
    focus_reference = fp - it
    previous_threads = torch.get_num_threads()
    active_threads = min(threads, previous_threads)
    try:
        torch.set_num_threads(active_threads)
        x64 = x.double()
        delta = torch.empty((m, n), dtype=torch.float64)
        sum_fp2 = sum_it2 = sum_diff2 = sum_products = 0.0
        focus_max_abs = torch.zeros(len(rows), dtype=torch.float64)
        focus_x_norm = torch.linalg.vector_norm(x64[rows], dim=1, keepdim=True)
        for start in range(0, n, 4 * BLOCK):
            stop = min(start + 4 * BLOCK, n)
            a, b = (
                _decode_tile(operands[fmt], modes[fmt], start, stop)
                for fmt in ("fp8", "int8")
            )
            diff = a - b
            out = x64 @ diff.T
            if not torch.isfinite(out).all():
                raise ValueError("Nonfinite value in the all-token FP64 weight term")
            delta[:, start:stop] = out
            sum_fp2 += a.square().sum().item()
            sum_it2 += b.square().sum().item()
            sum_diff2 += diff.square().sum().item()
            sum_products += (a * b).sum().item()

            # One dot with Wf-Wi vs the difference of two independent FP64 dots.
            # Bound their rounding difference using K and row L2 norms, including
            # cancellations where a relative tolerance on the result is ill-defined.
            weight_norms = a.norm(dim=1) + b.norm(dim=1)
            atol = 4 * k * torch.finfo(torch.float64).eps * focus_x_norm * weight_norms
            err = (out[rows] - focus_reference[:, start:stop]).abs()
            if not torch.all(err <= atol):
                raise ValueError(
                    f"Weight term disagrees with archived FP64 projections at outputs {start}..{stop - 1}"
                )
            focus_max_abs = torch.maximum(focus_max_abs, err.amax(dim=1))
    finally:
        torch.set_num_threads(previous_threads)

    norm_fp, norm_it, norm_diff = map(math.sqrt, (sum_fp2, sum_it2, sum_diff2))
    return delta, {
        "definition": "shared BF16 input times (effective FP8 weight minus effective INT8 weight), CPU FP64",
        "shape": list(delta.shape),
        "dtype": str(delta.dtype),
        "norm_output_sha256": x_hash,
        "delta_sha256": digest(delta),
        "cpu_threads": active_threads,
        "weight_statistics": {
            "matrix_shape": [n, k],
            "fp8_frobenius": norm_fp,
            "int8_frobenius": norm_it,
            "difference_frobenius": norm_diff,
            "difference_over_int8_frobenius": norm_diff / norm_it if norm_it else None,
            "cosine": sum_products / (norm_fp * norm_it)
            if norm_fp and norm_it
            else None,
        },
        "max_abs_error_vs_archived_weight_term_by_target": {
            str(r + 1): e for r, e in zip(rows, focus_max_abs.tolist(), strict=True)
        },
        "elapsed_s": round(monotonic() - start_time, 3),
    }
