"""Teacher-force GPQA #71 through the single-card 38-layer stream in two modes."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from checkpoint_paths import checkpoint_path

PROBE = 20722
HISTORY_SHA = "fa651ba5f71164c9ea7391ee2c05da9cd729f30addb95a7a144355a5306a43fa"
MODULES = [f"model.layers.{i}.self_attn.{j}.o_proj" for i in range(38) for j in (0, 1)]


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def load_history(positions):
    case = json.loads(positions.read_text())["generic"]
    ids = json.loads(positions.with_name("generic_history.json").read_text())
    if case["prediction_row"] != 71 or len(ids) != 9538 or digest(ids) != HISTORY_SHA:
        raise ValueError("Expected the archived 9538-token history of prediction #71")
    for name, p in (("before", 9442), ("first_word", 9506), ("word_32", 9537)):
        mark = case["points"][name]
        if (
            mark["target_position"],
            mark["input_position"],
            mark["target_id"],
            mark["input_id"],
            mark["prefix_sha256"],
        ) != (p, p - 1, ids[p], ids[p - 1], digest(ids[:p])):
            raise ValueError(
                f"{name}: position, token or prefix hash differs from the archive"
            )
    if ids[9505] == PROBE or ids[9506:] != [PROBE] * 32:
        raise ValueError(
            "Archived onset is not the first of 32 consecutive probe tokens"
        )
    return ids, case["points"]


def score_rows(logits, ids, start, stop, probe):
    if (
        logits.ndim != 2
        or logits.shape[0] != stop - start
        or logits.shape[1] < 2
        or not 0 <= probe < logits.shape[1]
        or not 1 <= start < stop <= len(ids)
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("Invalid score window, vocabulary or non-finite logits")
    scores = []
    for pos, row in enumerate(logits, start):
        val = row[probe]
        rank = 1 + int((row > val).sum())
        last_tied = int((row >= val).sum())
        others = row.clone()
        others[probe] = -torch.inf
        competitor = int(others.argmax())
        scores.append(
            {
                "target_position": pos,
                "logit_row": pos - 1,
                "target_id": ids[pos],
                "rank": rank,
                "last_tied_rank": last_tied,
                "probe_logit": float(val),
                "competitor_id": competitor,
                "competitor_logit": float(row[competitor]),
                "gap": float(val - row[competitor]),
            }
        )
    return scores


class LoopReplay:
    modules = MODULES

    def __init__(self, arm, ids, marks):
        self.arm = arm
        self.ids = ids
        self.start = marks["before"]["target_position"]
        self.stop = marks["word_32"]["target_position"] + 1
        self.executed = []
        self.scores = []

    def project(self, x, reader, prefix, fp8_linear):
        if prefix != self.modules[len(self.executed)] or x.dtype != torch.bfloat16:
            raise ValueError(f"Unexpected projection or input dtype at {prefix}")
        if not reader.has(prefix + ".weight_scale_inv"):
            raise ValueError(f"{prefix}: missing FP8 weight scales")
        if self.arm == "bf16":
            weight, _ = reader.get_linear_weight(prefix)
            out = F.linear(x, weight.to(device=x.device, dtype=torch.bfloat16))
        elif self.arm == "fp8":
            out = fp8_linear(x, reader, prefix, x.device)
        else:
            raise ValueError(f"Unknown arm {self.arm}")
        self.executed.append(prefix)
        return out

    def record_scores(self, logits):
        if self.executed != self.modules:
            raise ValueError(f"{self.arm}: incomplete o_proj coverage")
        self.scores = score_rows(logits, self.ids, self.start, self.stop, PROBE)


def compare(fp8, bf16, onset):
    rows = []
    for a, b in zip(fp8, bf16, strict=True):
        pos = a["target_position"]
        if (pos, a["target_id"]) != (b["target_position"], b["target_id"]):
            raise ValueError("Score rows differ between arms")
        rows.append(
            {
                "position": pos,
                "offset": pos - onset,
                "target": a["target_id"],
                "fp8": a,
                "bf16": b,
                "rank_change": b["rank"] - a["rank"],
                "gap_change": b["gap"] - a["gap"],
            }
        )
    return rows


def save(directory, name, report):
    with tempfile.NamedTemporaryFile("w", dir=directory, delete=False) as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(directory / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, required=True)
    parser.add_argument("--model-path", type=checkpoint_path, required=True)
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="Parent of a fresh run directory"
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--expert-chunk", type=int, default=64)
    args = parser.parse_args()
    if args.expert_chunk < 1:
        parser.error("--expert-chunk must be positive")
    ids, marks = load_history(args.positions)
    args.out_dir.mkdir(exist_ok=True, parents=True)
    run = Path(tempfile.mkdtemp(prefix="generic71_", dir=args.out_dir))
    meta = {
        "row": 71,
        "probe_id": PROBE,
        "seq_len": len(ids),
        "input_sha256": HISTORY_SHA,
        "points": marks,
        "model_path": str(args.model_path.resolve()),
        "positions": str(args.positions.resolve()),
        "device": args.device,
        "expert_chunk": args.expert_chunk,
    }
    print("RUN", run, "INPUT", json.dumps(meta), flush=True)
    os.environ.setdefault("SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8", "0")
    import torch_npu  # noqa: F401

    from verify_38layer_stream import run_streaming_38layer

    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    tokens = torch.tensor(ids, dtype=torch.int32)
    results = {}
    for arm in ("fp8", "bf16"):
        print("START", arm, flush=True)
        replay = LoopReplay(arm, ids, marks)
        status = run_streaming_38layer(
            args.model_path,
            device,
            tokens,
            0,
            38,
            1,
            args.expert_chunk,
            None,
            loop_replay=replay,
        )
        if len(replay.scores) != replay.stop - replay.start:
            raise RuntimeError(f"{arm}: incomplete LM-head scores")
        # Existing per-layer CPU sim thresholds are diagnostics even for the BF16 arm.
        results[arm] = replay.scores
        save(
            run,
            arm + ".json",
            dict(
                **meta,
                arm=arm,
                modules=replay.executed,
                cpu_reference_warn=bool(status),
                scores=replay.scores,
            ),
        )
        print(
            "ARM",
            arm,
            "modules",
            len(replay.executed),
            "scores",
            len(replay.scores),
            flush=True,
        )

    onset = marks["first_word"]["target_position"]
    rows = compare(results["fp8"], results["bf16"], onset)
    for row in rows:
        a, b = row["fp8"], row["bf16"]
        print(
            f"POSITION {row['position']} offset={row['offset']:+d} target={row['target']} "
            f"rank(fp8/bf16)={a['rank']}/{b['rank']} gap(fp8/bf16)={a['gap']:+.6f}/{b['gap']:+.6f} "
            f"delta_gap={row['gap_change']:+.6f}"
        )
    loop = [r for r in rows if r["offset"] >= 0]
    summary = {
        arm: {
            "strict_top1": sum(r[arm]["gap"] > 0 for r in loop),
            "first_strict_top1": next(
                (r["position"] for r in loop if r[arm]["gap"] > 0), None
            ),
            "mean_gap": sum(r[arm]["gap"] for r in loop) / len(loop),
        }
        for arm in results
    }
    save(run, "comparison.json", dict(**meta, scores=rows, repeat_window=summary))
    print("REPEAT_WINDOW", json.dumps(summary), "\nREPORT", run / "comparison.json")


if __name__ == "__main__":
    main()
