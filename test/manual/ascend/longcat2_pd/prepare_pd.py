#!/usr/bin/env python3
"""Prepare a private two-layer CT model view and frozen PP1 PD runtime."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

REV = "c0e9d9a0cc6b1a37e41677faf0c961fedc668af7"
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--source", default="/home/hanwlax/workspace/sglang")
p.add_argument("--model", default="/home/l00951279/longcat2/LongCat-2.0-INT8-part")
p.add_argument("--layers", type=int, default=2)
a = p.parse_args()
base = Path(__file__).resolve().parent
runtime = base / "runtime_pd"
model = base / f"model_cut{a.layers}"
source = Path(a.model).resolve()
config = json.loads((source / "config.json").read_text())
assert 1 <= a.layers <= config.get("num_hidden_layers", config["num_layers"])
manager_rel = "python/sglang/srt/model_executor/model_runner_components/ngram_embedding_manager.py"
seed = (base / "prebuilt_seed.txt").read_text()
if not (runtime / "receipt.json").exists():
    runtime.mkdir(exist_ok=False)
    archive = subprocess.Popen(["git", "-C", a.source, "archive", REV, "python"], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=archive.stdout, mode="r|") as tar:
        tar.extractall(runtime, filter="data")
    if archive.wait():
        raise RuntimeError("git archive failed")
    manager = runtime / manager_rel
    text = manager.read_text()
    anchor = "        if batch.forward_mode == ForwardMode.EXTEND:"
    assert text.count(anchor) == 1
    text = text.replace(anchor, "        if batch.forward_mode.is_prebuilt():\n"
                        "            self._seed_prebuilt_token_table(batch)\n"
                        "        elif batch.forward_mode == ForwardMode.EXTEND:")
    anchor = "    def _prepare_engram_history("
    assert text.count(anchor) == 1
    text = text.replace(anchor, seed + "\n" + anchor)
    ast.parse(text)
    manager.write_text(text)
    (runtime / "receipt.json").write_text(json.dumps({
        "revision": REV, "pd_seed_commit": "0378c1ee5fd2627b314f3bea64a9093f4ee9fa40",
        "manager_sha256": hashlib.sha256(manager.read_bytes()).hexdigest(),
        "overlap_schedule": False}, indent=2))
receipt = json.loads((runtime / "receipt.json").read_text())
assert receipt["revision"] == REV
assert hashlib.sha256((runtime / manager_rel).read_bytes()).hexdigest() == receipt["manager_sha256"]
original = json.loads((source / "model.safetensors.index.json").read_text())
def retain(name):
    match = re.match(r"model\.layers\.(\d+)\.", name)
    return match is None or int(match[1]) < a.layers
weight_map = {k: v for k, v in original["weight_map"].items() if retain(k)}
shards = set(weight_map.values())
missing = sorted(s for s in shards if not (source / s).is_file())
assert not missing, f"Missing shards: {missing}"
config.update(num_layers=a.layers, num_hidden_layers=a.layers,
              model_type="longcat_flash", architectures=["LongcatFlashForCausalLM"])
if "compression_config" in config:
    config["quantization_config"] = config["compression_config"]
config["routed_scaling_factor"] = float(config["routed_scaling_factor"])
config.pop("auto_map", None)
if model.exists():
    assert json.loads((model / "config.json").read_text()) == config, "Existing model view differs"
    (model / "config.json").write_text(json.dumps(config, indent=2))
else:
    model.mkdir()
    for f in source.iterdir():
        if f.name in ("config.json", "model.safetensors.index.json"):
            continue
        if f.is_file() and (f.suffix != ".safetensors" or f.name in shards):
            (model / f.name).symlink_to(f)
    (model / "config.json").write_text(json.dumps(config, indent=2))
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}, indent=2))
print(json.dumps({"runtime": str(runtime), "model": str(model), "layers": a.layers,
                  "linked_shards": len(shards), "receipt": receipt}, indent=2))
