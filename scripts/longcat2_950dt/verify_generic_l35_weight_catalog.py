"""Read matching FFN channels and hidden coordinates from LongCat checkpoint shards."""

from pathlib import Path

import torch
from verify_cpu_ref import SafetensorsReader
from verify_generic_int8_38l import FLOAT, Int8Reader
from verify_generic_l35_branches import file_sha
from verify_generic_l35_dense import digest
from verify_generic_l35_up_reference import BLOCK


def _index(values, size):
    if values is None:
        return torch.arange(size, dtype=torch.long)
    index = torch.as_tensor(values)
    if (
        index.ndim != 1
        or index.device.type != "cpu"
        or index.dtype not in (torch.long, torch.int)
    ):
        raise ValueError("Expected one-dimensional CPU integer indices")
    if index.numel() and (index.min().item() < 0 or index.max().item() >= size):
        raise IndexError(f"Weight sample outside axis of size {size}")
    return index.long()


class Projection:
    """Expose [FFN channel, hidden feature] while keeping the source weight encoded."""

    def __init__(self, weight, scale, mode, down, metadata):
        self._weight = weight
        self._scale = scale
        self._mode = mode
        self._down = down
        self.shape = tuple(reversed(weight.shape)) if down else tuple(weight.shape)
        self.metadata = metadata

    def encoded_operands(self):
        """Return the stored codes and multipliers for read-only inspection in [out, in] order."""
        if self._down or self._mode not in {"block_fp8", "per_channel_int8"}:
            raise ValueError("Expected a quantized, non-transposed projection")
        return self._weight, self._scale

    def sample(self, rows, cols):
        """Decode only the selected Cartesian product. None selects the entire axis."""
        channels = _index(rows, self.shape[0])
        hidden = _index(cols, self.shape[1])
        raw_row, raw_col = (
            (hidden[None, :], channels[:, None])
            if self._down
            else (channels[:, None], hidden[None, :])
        )
        if self._mode == "block_fp8":
            # CPU advanced indexing is implemented on bytes on older torch versions.
            codes = self._weight.view(torch.uint8)[raw_row, raw_col].view(
                self._weight.dtype
            )
            values = (
                codes.float() * self._scale[raw_row // BLOCK, raw_col // BLOCK].float()
            )
        else:
            values = self._weight[raw_row, raw_col]
            if self._mode == "per_channel_int8":
                values = values.float() * self._scale[raw_row].float()
            elif self._mode == "int8_floating_fallback":
                values = values.to(torch.bfloat16)
            values = values.float()
        if not torch.isfinite(values).all():
            raise ValueError(
                f"Nonfinite effective weight sample in {self.metadata['weight_key']}"
            )
        return values


class WeightCatalog:
    """Open one indexed checkpoint; one matrix call reads its raw weight and multipliers."""

    def __init__(self, path, fmt):
        if fmt not in {"fp8", "int8", "bf16"}:
            raise ValueError(f"Unknown checkpoint format: {fmt}")
        self.fmt = fmt
        self.path = Path(path).resolve(strict=True)
        self._reader = (Int8Reader if fmt == "int8" else SafetensorsReader)(self.path)
        config = self._reader.config
        quant = config.get("quantization_config") or {}
        self.metadata = {
            "format": fmt,
            "checkpoint": str(self.path),
            "config_sha256": file_sha(self.path / "config.json"),
            "index_sha256": file_sha(self.path / "model.safetensors.index.json"),
            "config": {
                key: config[key]
                for key in (
                    "_name_or_path",
                    "_commit_hash",
                    "model_type",
                    "architectures",
                    "num_hidden_layers",
                    "hidden_size",
                    "torch_dtype",
                )
                if key in config
            },
            "quantization_config": {
                key: quant[key]
                for key in (
                    "quant_method",
                    "weight_block_size",
                    "activation_scheme",
                    "fmt",
                )
                if key in quant
            },
        }

    def has(self, prefix):
        return self._reader.has(prefix + ".weight")

    def matrix(self, prefix, expected=None):
        """Optionally verify the entire target weight and scale against audit metadata."""
        part = prefix.rsplit(".", 1)[-1]
        if part not in {"gate_proj", "up_proj", "down_proj"}:
            raise ValueError(f"Expected a dense gate, up or down projection: {prefix}")
        reader = self._reader
        wkey = prefix + ".weight"
        if not reader.has(wkey) or reader.has(prefix + ".bias"):
            raise ValueError(
                f"Missing weight or unexpected bias: {wkey} in {self.path}"
            )
        skeys = [
            k
            for k in ("weight_scale", "weight_scale_inv")
            if reader.has(prefix + "." + k)
        ]
        scale_key = skeys[0] if skeys else None
        allowed = {"int8": "weight_scale", "fp8": "weight_scale_inv", "bf16": None}[
            self.fmt
        ]
        if skeys and skeys != [allowed]:
            raise ValueError(f"{self.fmt}: unexpected scale keys {skeys} for {wkey}")
        skey = prefix + "." + scale_key if scale_key else None
        # Int8Reader.operands normalizes the per-output scale to [N] before its archive hash.
        if self.fmt == "int8":
            weight, scale = reader.operands(prefix)
        else:
            weight = reader.get_raw(wkey)
            scale = reader.get_raw(skey) if skey else None
        if weight.ndim != 2 or min(weight.shape) < 1:
            raise ValueError(f"Expected a nonempty matrix: {wkey}")
        n, k = weight.shape
        if scale is not None:
            if self.fmt == "fp8":
                if (
                    weight.dtype != torch.float8_e4m3fn
                    or not scale.is_floating_point()
                    or scale.shape
                    != ((n + BLOCK - 1) // BLOCK, (k + BLOCK - 1) // BLOCK)
                    or tuple(reader.block_size) != (BLOCK, BLOCK)
                ):
                    raise ValueError(
                        f"{wkey}: expected E4M3FN with 128x128 block scales"
                    )
                mode = "block_fp8"
            else:
                mode = "per_channel_int8"
        elif (
            self.fmt == "bf16" and weight.dtype != torch.bfloat16
        ) or weight.dtype not in FLOAT:
            raise ValueError(
                f"{self.fmt}: unexpected unscaled {weight.dtype} for {wkey}"
            )
        else:
            mode = "int8_floating_fallback" if self.fmt == "int8" else "floating"

        def shard(key):
            return str((self.path / reader.weight_map[key]).resolve(strict=True))

        meta = {
            "weight_key": wkey,
            "weight_shard": shard(wkey),
            "weight_dtype": str(weight.dtype),
            "weight_shape": list(weight.shape),
            "scale_key": skey,
            "scale_shard": shard(skey) if skey else None,
            "scale_dtype": str(scale.dtype) if skey else None,
            "scale_storage_shape": list(reader.get_raw(skey).shape) if skey else None,
            "effective_weight_scheme": mode,
            "ffn_axis_in_storage": 1 if part == "down_proj" else 0,
        }
        if expected is not None:
            record = {"scale_key": scale_key}
            for label, tensor in (("weight", weight), ("scale", scale)):
                record[f"{label}_dtype"] = (
                    str(tensor.dtype) if tensor is not None else None
                )
                record[f"{label}_shape"] = (
                    list(tensor.shape) if tensor is not None else None
                )
                record[f"{label}_sha256"] = (
                    digest(tensor) if tensor is not None else None
                )
            if record != expected:
                raise ValueError(
                    f"{self.fmt}: {wkey} or its scale differs from the archived audit"
                )
            meta["verified_archive"] = record
        return Projection(weight, scale, mode, part == "down_proj", meta)
