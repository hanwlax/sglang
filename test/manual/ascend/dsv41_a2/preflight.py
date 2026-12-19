"""Offline checks for the two-node A2 Flash-1214 W4A8 recipe."""

import argparse
import json
import zipfile
from pathlib import Path


def check_kernel(wheel: Path):
    # Public operators are lazy. Importing their wrappers alone won't detect an
    # A3-only vendor payload in an otherwise valid arch 2201 wheel.
    required = {
        "sgl_ops_transformer": {
            "sparse_flash_mla",
            "sparse_flash_mla_metadata",
            "lightning_indexer_v2",
            "sparse_lightning_indexer",
        },
        "sgl_ops_transformer_experimental": {"compressor_v2", "mhc_pre_sinkhorn_v2"},
        "sgl_ops_transformer_dsv4": {"mhc_post", "inplace_partial_rotary_mul"},
    }
    with zipfile.ZipFile(wheel) as archive:
        manifest = json.loads(archive.read("sgl_kernel_npu/_build_manifest.json"))
        if "ascend910b" not in manifest["compute_units"]:
            raise ValueError("Missing native 910B kernels")
        vendors = {v["name"]: v for v in manifest["third_party"]}
        for name, ops in required.items():
            vendor = vendors.get(name)
            if not vendor or vendor["soc"] != "ascend910b":
                raise ValueError(f"Rebuild {name} with --third-party-soc ascend910b")
            if vendor["cann_version"] != "9.2.0":
                raise ValueError("This recipe checks CANN 9.2.0 profiles only")
            missing = ops.difference(vendor["ops"])
            if missing:
                raise ValueError(f"{name} missing {sorted(missing)}")
            prefix = (
                "sgl_kernel_npu/_cann/vendors/"
                + vendor["vendor_directory"]
                + "/op_impl/ai_core/tbe/kernel/ascend910b/"
            )
            if not any(
                item.filename.startswith(prefix)
                and item.filename.endswith(".o")
                and item.file_size
                for item in archive.infolist()
            ):
                raise ValueError(f"No 910B device objects in {name}")


def check_model(model: Path, attn_dp: int, host_uva: bool):
    config = json.loads((model / "config.json").read_text())
    cfg = {**(config.get("text_config") or {}), **config}
    ratios = cfg["compress_ratios"]
    if not set(ratios).intersection({1, 2}) or set(ratios) - {0, 1, 2}:
        raise ValueError("Expected the V4.1 low-ratio attention layout")
    for field in ("num_attention_heads", "o_groups"):
        if cfg[field] <= 0 or cfg[field] % (16 // attn_dp):
            raise ValueError(f"{field} must divide evenly across attention TP ranks")
    desc = json.loads((model / "quant_model_description.json").read_text())
    if not any(
        ".experts." in k and k.endswith(".weight") and v == "W4A8_DYNAMIC"
        for k, v in desc.items()
    ):
        raise ValueError("No ModelSlim W4A8_DYNAMIC expert weights found")
    if host_uva:
        tables = (
            desc.get("optional", {}).get("embedding_storage", {}).get("modules", {})
        )
        layers = cfg.get("engram_layer_ids") or []
        if not layers or any(
            tables.get(f"layers.{i}.engram.embed", {}).get("format") != "int8_sym"
            for i in layers
        ):
            raise ValueError("A2 host_uva needs INT8 storage on every Engram layer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--attn-dp", type=int, choices=(2, 16), default=2)
    parser.add_argument("--host-uva", action="store_true")
    args = parser.parse_args()
    check_kernel(args.wheel)
    check_model(args.model, args.attn_dp, args.host_uva)
    print("Wheel and model metadata checks passed. Device execution still required.")
