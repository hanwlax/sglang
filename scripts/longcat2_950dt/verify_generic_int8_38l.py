"""Score the archived GPQA #71 history with the 38-layer INT8 checkpoint on one NPU."""

import argparse
import json
import math
import tempfile
from itertools import groupby
from pathlib import Path

import torch
import torch.nn.functional as F

from checkpoint_paths import checkpoint_path
from verify_38layer_stream import run_streaming_38layer
from verify_cpu_ref import SafetensorsReader
from verify_generic_o_proj_38l import (
    HISTORY_SHA,
    MODULES,
    PROBE,
    LoopReplay,
    load_history,
    save,
)

FOCUS = (9487, 9506, 9507)
FLOAT = (torch.float32, torch.float16, torch.bfloat16)


class Int8Reader(SafetensorsReader):
    """BF16 attention and dynamic per-token / per-output-channel W8A8 FFNs."""

    def preflight(self):
        if (
            self.config.get("num_hidden_layers") or self.config.get("num_layers")
        ) != 38:
            raise ValueError("Supply the full 38-layer INT8 checkpoint")
        groups = {"dense": 0, "expert": 0}
        for lid in range(38):
            lp = f"model.layers.{lid}"
            dense = [f"{lp}.mlps.{i}" for i in (0, 1)]
            experts = [
                f"{lp}.mlp.experts.{i}" for i in range(self.config["n_routed_experts"])
            ]
            for kind, prefixes in (("dense", dense), ("expert", experts)):
                for prefix in prefixes:
                    for part in ("gate_proj", "up_proj", "down_proj"):
                        base = f"{prefix}.{part}"
                        if not self.has(base + ".weight"):
                            raise ValueError(
                                f"Missing {base}.weight in {self.model_path}"
                            )
                        groups[kind] += self.has(base + ".weight_scale")
        if not all(groups.values()):
            raise ValueError(
                f"Expected INT8 dense and expert weight_scale tensors: {groups}"
            )
        for key in self.weight_map:
            if (
                key.endswith(
                    (
                        ".weight_scale_inv",
                        ".weight_zero_point",
                        ".input_scale",
                        ".input_zero_point",
                        ".weight_packed",
                    )
                )
                and key.startswith("model.layers.")
                and int(key.split(".")[2]) < 38
            ):
                raise ValueError(f"Unsupported quantization operand {key}")
        return groups

    def get_raw(self, key):
        # Non-FFN consumers include fused QKV, absorbed KV, router, OE and head.
        # Never silently reinterpret raw integer codes as floating-point weights.
        value = super().get_raw(key)
        if value.dtype not in FLOAT or (
            key.endswith(".weight") and self.has(key[:-7] + ".weight_scale")
        ):
            raise ValueError(
                f"Expected a floating-point operand for {key}, got {value.dtype}"
            )
        return value

    def get_rows(self, key, row_indices):
        rows = super().get_rows(key, row_indices)
        if rows.dtype not in FLOAT:
            raise ValueError(f"Unsupported embedding dtype {key}: {rows.dtype}")
        return rows

    def operands(self, prefix):
        w = super().get_raw(prefix + ".weight")
        if self.has(prefix + ".bias") or w.ndim != 2:
            raise ValueError(f"{prefix}: expected bias-free matrix")
        if not self.has(prefix + ".weight_scale"):
            if w.dtype not in FLOAT:
                raise ValueError(f"{prefix}: missing channel scales for {w.dtype}")
            return w, None
        s = super().get_raw(prefix + ".weight_scale")
        if (
            w.dtype != torch.int8
            or s.dtype not in FLOAT
            or s.shape not in ((w.size(0),), (w.size(0), 1))
        ):
            raise ValueError(
                f"{prefix}: expected INT8 [N,K] and one floating scale per output"
            )
        return w, s.reshape(-1)

    def dense_mlp(self, x, prefix):
        def linear(value, part):
            from sglang.srt.hardware_backend.npu.utils import npu_format_cast

            weight, scale = self.operands(f"{prefix}.{part}")
            if scale is None:
                return F.linear(
                    value, weight.to(device=value.device, dtype=value.dtype)
                )
            q, sx = torch.ops.npu.npu_dynamic_quant(value)
            wt = npu_format_cast(weight.T.contiguous().to(value.device))
            return torch.ops.npu.npu_quant_matmul(
                q,
                wt,
                scale.to(value.device, torch.float32),
                pertoken_scale=sx.flatten(),
                output_dtype=value.dtype,
            )

        gate = linear(x, "gate_proj")
        up = linear(x, "up_proj")
        return linear((F.silu(gate.float()) * up.float()).to(x.dtype), "down_proj")

    def expert_mlp(self, x, prefixes, counts):
        # Each run has one operand format. Group counts and token slices must move together.
        sizes = counts.tolist()

        def scheme(i):
            return tuple(
                self.has(prefixes[i] + "." + p + ".weight_scale")
                for p in ("gate_proj", "up_proj", "down_proj")
            )

        def project(value, part, indices, gl):
            operands = [self.operands(f"{prefixes[i]}.{part}") for i in indices]
            return grouped(value, gl, operands)

        outputs = []
        start = 0
        for _, group in groupby(range(len(prefixes)), key=scheme):
            indices = list(group)
            end = start + sum(sizes[i] for i in indices)
            gl = counts[indices[0] : indices[-1] + 1].contiguous()

            tokens = x[start:end]
            gate = project(tokens, "gate_proj", indices, gl)
            up = project(tokens, "up_proj", indices, gl)
            act = (F.silu(gate.float()) * up.float()).to(x.dtype)
            outputs.append(project(act, "down_proj", indices, gl))
            start = end
        if start != x.size(0):
            raise ValueError("Expert row counts do not cover routed tokens")
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


def grouped(x, counts, operands):
    from sglang.srt.hardware_backend.npu.utils import npu_format_cast

    weights = torch.stack([w.T.contiguous() for w, _ in operands]).to(x.device)
    kw = {}
    value = x
    if operands[0][1] is not None:
        value, sx = torch.ops.npu.npu_dynamic_quant(x)
        weights = npu_format_cast(weights)
        scales = torch.stack([s for _, s in operands]).to(x.device, torch.bfloat16)
        kw.update(scale=[scales], per_token_scale=[sx.flatten()])
    else:
        weights = weights.to(x.dtype)
    return torch.ops.npu.npu_grouped_matmul(
        x=[value],
        weight=[weights],
        group_list=counts,
        group_list_type=1,
        group_type=0,
        split_item=2,
        output_dtype=x.dtype,
        **kw,
    )[0]


class Int8Window(LoopReplay):
    def project(self, x, reader, prefix, linear):
        if prefix != MODULES[len(self.executed)]:
            raise ValueError(f"Unexpected attention projection: {prefix}")
        result = linear(x, reader, prefix, x.device)
        self.executed.append(prefix)
        return result


def read_baseline(path, ids, marks):
    report = json.loads(path.read_text())
    if (
        report["row"],
        report["seq_len"],
        report["probe_id"],
        report["input_sha256"],
        report["points"],
    ) != (71, len(ids), PROBE, HISTORY_SHA, marks):
        raise ValueError("FP8 baseline and INT8 history/score positions differ")
    scores = [item["fp8"] for item in report["scores"]]
    start = marks["before"]["target_position"]
    if len(scores) != len(ids) - start:
        raise ValueError("Incomplete FP8 score window")
    for pos, row in enumerate(scores, start):
        if (row["target_position"], row["logit_row"], row["target_id"]) != (
            pos,
            pos - 1,
            ids[pos],
        ):
            raise ValueError(f"Misaligned FP8 logits at {pos}")
        if (
            row["competitor_id"] == PROBE
            or not math.isfinite(row["gap"])
            or row["gap"] != row["probe_logit"] - row["competitor_logit"]
        ):
            raise ValueError(f"Invalid FP8 competitor or gap at {pos}")
    return report, scores


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model-path", type=checkpoint_path, required=True)
    for arg in ("positions", "fp8-report", "out-dir"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--device", type=int, default=0)
    cli.add_argument("--expert-chunk", type=int, help="Default: same as archived FP8")
    args = cli.parse_args()
    ids, marks = load_history(args.positions)
    baseline, fp8 = read_baseline(args.fp8_report, ids, marks)
    chunk = baseline["expert_chunk"] if args.expert_chunk is None else args.expert_chunk
    if chunk <= 0:
        cli.error("expert chunk must be positive")
    reader = Int8Reader(args.model_path)
    coverage = reader.preflight()
    from transformers import AutoTokenizer

    def vocab(path):
        return AutoTokenizer.from_pretrained(
            path, trust_remote_code=True, local_files_only=True
        ).get_vocab()

    fp8_model = checkpoint_path(baseline["model_path"])
    fp8_vocab_size = json.loads((fp8_model / "config.json").read_text())["vocab_size"]
    int8_vocab = vocab(args.model_path)
    if (
        int8_vocab != vocab(fp8_model)
        or reader.config["vocab_size"] != fp8_vocab_size
        or max(ids) >= reader.config["vocab_size"]
    ):
        raise ValueError(
            "FP8 and INT8 tokenizer IDs or checkpoint vocabulary do not match"
        )
    import torch_npu  # noqa: F401

    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="generic71_int8_", dir=args.out_dir))
    print("RUN", run, "INPUT", HISTORY_SHA, "INT8_SCALE_COUNTS", coverage, flush=True)
    replay = Int8Window("int8", ids, marks)
    run_streaming_38layer(
        args.model_path,
        device,
        torch.tensor(ids, dtype=torch.int32),
        0,
        38,
        1,
        chunk,
        None,
        loop_replay=replay,
        int8_reader=reader,
    )
    rows = []
    for a, b in zip(fp8, replay.scores, strict=True):
        pos = a["target_position"]
        if b["target_position"] != pos:
            raise ValueError(f"INT8 position mismatch at {pos}")
        change = b["gap"] - a["gap"]
        rows.append(
            {"position": pos, "fp8": a, "int8": b, "delta_gap_int8_minus_fp8": change}
        )
        if pos in FOCUS:
            print(
                f"FOCUS {pos} rank(fp8/int8)={a['rank']}/{b['rank']} "
                f"gap(fp8/int8)={a['gap']:+.6f}/{b['gap']:+.6f} delta_gap={change:+.6f} "
                f"competitor(fp8/int8)={a['competitor_id']}/{b['competitor_id']}",
                flush=True,
            )
    save(
        run,
        "comparison.json",
        {
            "row": 71,
            "seq_len": len(ids),
            "probe_id": PROBE,
            "input_sha256": HISTORY_SHA,
            "points": marks,
            "model_path": str(args.model_path.resolve()),
            "device": args.device,
            "fp8_report": str(args.fp8_report.resolve()),
            "expert_chunk": chunk,
            "modules": replay.executed,
            "scale_counts": coverage,
            "scores": rows,
        },
    )
    print("REPORT", run / "comparison.json")


if __name__ == "__main__":
    main()
