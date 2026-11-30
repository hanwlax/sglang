"""Prepare a reduced-expert checkpoint and exact-token decode benchmark inputs."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def keep_tensor(name, experts):
    if re.search(r"(?:^|\.)mtp(?:\.|$)", name):
        return False
    expert = re.search(r"\.mlp\.experts\.(\d+)\.", name)
    return not expert or int(expert[1]) < experts


def model(args):
    from safetensors import safe_open
    from safetensors.torch import save_file

    source = args.source.resolve()
    cfg = json.loads((source / "config.json").read_text())
    layers = cfg.get("num_hidden_layers") or cfg.get("num_layers")
    if layers != 38:
        raise ValueError(f"Expected full 38 blocks, got {layers}")
    old_experts = cfg["n_routed_experts"]
    old_zero_experts = cfg.get("zero_expert_num", 0)
    topk = args.topk if args.topk is not None else cfg["moe_topk"]
    if topk != cfg["moe_topk"]:
        raise ValueError("Performance preparation must preserve the original moe_topk")
    if not 8 <= args.experts <= old_experts or args.experts % args.ep_size:
        raise ValueError("Experts must be >= TP8 and divisible by the selected EP size")
    intermediate = cfg.get("expert_ffn_hidden_size", 2048)
    moe_tp = 8 // args.ep_size
    if intermediate % moe_tp or (intermediate // moe_tp) % 128:
        raise ValueError(f"Expert intermediate={intermediate}, MoE TP={moe_tp}: block-128 misalignment")
    if not 1 <= topk <= args.experts:
        raise ValueError("Require 1 <= topk <= experts")
    scaled_zero = old_zero_experts * args.experts
    if scaled_zero % old_experts:
        raise ValueError("Expert count must preserve the exact routed/identity expert ratio")
    zero_experts = scaled_zero // old_experts
    router_rows = list(range(args.experts)) + list(
        range(old_experts, old_experts + zero_experts)
    )
    if cfg.get("quantization_config", {}).get("quant_method") != "fp8":
        raise ValueError("This preparation expects the full FP8 checkpoint")
    index = json.loads((source / "model.safetensors.index.json").read_text())
    actual_layers = {
        int(match[1])
        for key in index["weight_map"]
        if (match := re.search(r"model\.layers\.(\d+)\.", key))
    }
    if actual_layers != set(range(38)):
        raise ValueError(f"Checkpoint must contain all 38 blocks, got {sorted(actual_layers)}")
    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    retained = {}
    total = 0
    for filename in sorted(set(index["weight_map"].values())):
        with safe_open(source / filename, framework="pt", device="cpu") as shard:
            keys = list(shard.keys())
            selected = [k for k in keys if keep_tensor(k, args.experts)]
            if not selected:
                continue
            router_keys = [k for k in selected if ".mlp.router." in k]
            rewrite = len(selected) != len(keys) or bool(router_keys)
            tensors = {}
            for key in selected:
                if key in router_keys:
                    t = shard.get_tensor(key)
                    expected = old_experts + old_zero_experts
                    if t.shape[0] != expected:
                        raise ValueError(f"Unexpected router shape {key}: {t.shape}")
                    tensors[key] = t[router_rows].contiguous()
                    size = tensors[key].numel() * tensors[key].element_size()
                else:
                    sl = shard.get_slice(key)
                    dtype = sl.get_dtype()
                    sizes = {"F8_E4M3": 1, "F8_E5M2": 1, "BF16": 2,
                             "F16": 2, "F32": 4, "I64": 8, "I32": 4}
                    if dtype not in sizes:
                        raise ValueError(f"Unhandled dtype {dtype} in {key}")
                    size = math.prod(sl.get_shape()) * sizes[dtype]
                    if rewrite:
                        tensors[key] = shard.get_tensor(key)
                total += size
                retained[key] = filename
            target = dest / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            if rewrite:
                save_file(tensors, target, metadata={"format": "pt"})
            else:
                target.symlink_to(source / filename)
            print(json.dumps({"file": filename, "retained": len(selected),
                              "original": len(keys), "action": "write" if rewrite else "symlink"}), flush=True)
    for filename in source.iterdir():
        if filename.is_file() and filename.suffix in {".json", ".py", ".model", ".txt", ".jinja"}:
            if filename.name not in {"config.json", "model.safetensors.index.json"}:
                (dest / filename.name).symlink_to(filename)
    cfg.update(num_layers=38, num_hidden_layers=38, ep_size=args.ep_size, n_routed_experts=args.experts,
               moe_topk=topk, zero_expert_num=zero_experts,
               ngram_embedding_use_global_tp=True)
    write_json(dest / "config.json", cfg)
    write_json(dest / "model.safetensors.index.json",
               {"metadata": {"total_size": total}, "weight_map": retained})
    write_json(dest / "PERF_PREPARATION.json", {"source": str(source), "blocks": 38,
               "experts_before": old_experts, "experts_after": args.experts,
               "moe_topk": topk, "zero_experts_before": old_zero_experts,
               "zero_experts_after": zero_experts,
               "tp_size": 8, "ep_size": args.ep_size, "moe_tp_size": moe_tp,
               "expert_intermediate_per_partition": intermediate // moe_tp,
               "original_compute_equivalence_verified": False,
               "limitation": "Router pool, realized identity choices, expert grouping and weight reuse change",
               "retained_tensor_bytes": total, "mtp_weights_retained": False})
    print(f"Prepared {dest}, retained tensor bytes={total}")


def dataset(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    text = ("This document is a synthetic inference benchmark. "
            "Read the context and continue with a detailed explanation.\n")
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError("Tokenizer produced no tokens")
    prompt = (ids * ((65536 + len(ids) - 1) // len(ids)))[:65536]
    digest = hashlib.sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "prefix.json", prompt)
    with (args.out / "requests.jsonl").open("w") as f:
        for rank in range(8):
            for slot in range(4):
                req = {"rid": f"d64k-dp{rank}-slot{slot}", "input_ids": prompt,
                       "routed_dp_rank": rank, "stream": True,
                       "sampling_params": {"temperature": 0.0, "max_new_tokens": 1024,
                                           "ignore_eos": True}}
                f.write(json.dumps(req, separators=(",", ":")) + "\n")
    write_json(args.out / "manifest.json", {"input_tokens": 65536, "output_tokens": 1024,
               "requests": 32, "dp": 8, "requests_per_dp": 4,
               "prefix_sha256": digest, "tokenizer": str(args.tokenizer),
               "all_input_ids_identical": True})
    print(json.dumps({"directory": str(args.out), "prefix_sha256": digest,
                      "input_tokens": len(prompt), "requests": 32}))


def check(args):
    """Verify vendor imports and native model selection without loading weights."""
    import importlib
    import inspect
    from types import SimpleNamespace

    import acl
    import sglang
    from sglang.srt.configs.model_config import ModelImpl
    from sglang.srt.hf_transformers import get_config
    from sglang.srt.model_loader.utils import get_model_architecture
    from sglang.srt.models.registry import ModelRegistry

    print("ACL_IMPORT_OK", acl.__file__, flush=True)
    print("SGLANG_SOURCE", sglang.__file__, flush=True)
    config = get_config(str(args.dest.resolve()), trust_remote_code=True,
                        model_override_args=json.loads(args.model_override_args))
    print("LOADED_CONFIG", json.dumps({
        "class": type(config).__module__, "architectures": config.architectures,
        "model_type": config.model_type,
        "num_hidden_layers": getattr(config, "num_hidden_layers", None),
        "n_routed_experts": getattr(config, "n_routed_experts", None),
    }), flush=True)
    # Show the actual exception if registry discovery swallowed a model import.
    importlib.import_module("sglang.srt.models.longcat_flash")
    if not ModelRegistry.is_arch_supported("LongcatFlashForCausalLM"):
        raise RuntimeError("Native LongCat is not registered; check disabled architectures and import logs")
    model_class, arch = get_model_architecture(SimpleNamespace(
        hf_config=config, quantization="fp8", model_impl=ModelImpl.SGLANG))
    if arch != "LongcatFlashForCausalLM" or model_class.__module__ != "sglang.srt.models.longcat_flash":
        raise RuntimeError(f"Unexpected model selection: {arch}, {model_class.__module__}")
    print("NATIVE_MODEL_OK", inspect.getfile(model_class), flush=True)
    if getattr(config, "ngram_embedding_use_global_tp", False):
        from sglang.srt.layers.n_gram_embedding import NgramEmbedding

        if "use_global_tp_for_oe" not in inspect.signature(NgramEmbedding).parameters:
            raise RuntimeError("Framework lacks global-TP OE support; use the updated performance checkout")
        count = (config.ngram_embedding_n - 1) * config.ngram_embedding_k
        rows = sum(config.ngram_embedding_m + 2 * i + 1 for i in range(count))
        columns = config.hidden_size // count
        total = rows * columns * 2  # This launcher uses BF16 embeddings.
        print("OE_BF16_WEIGHTS", json.dumps({"global_tp": 8,
              "full_gib": total / 2**30, "per_card_gib": total / 8 / 2**30}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    m = sub.add_parser("model")
    m.add_argument("--source", required=True, type=Path)
    m.add_argument("--dest", required=True, type=Path)
    m.add_argument("--experts", type=int, default=12)
    m.add_argument("--ep-size", type=int, choices=[1, 2, 4, 8], default=1)
    m.add_argument("--topk", type=int)
    d = sub.add_parser("dataset")
    d.add_argument("--tokenizer", required=True)
    d.add_argument("--out", required=True, type=Path)
    c = sub.add_parser("check")
    c.add_argument("--dest", required=True, type=Path)
    c.add_argument("--model-override-args", default="{}")
    args = parser.parse_args()
    {"model": model, "dataset": dataset, "check": check}[args.action](args)
