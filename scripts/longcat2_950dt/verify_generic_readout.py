"""Attribute the GPQA 71 fixed-pair gap using the archived 38-layer scores."""

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from checkpoint_paths import checkpoint_path
from verify_38layer_stream import run_streaming_38layer
from verify_cpu_ref import SafetensorsReader
from verify_generic_int8_38l import read_baseline
from verify_generic_o_proj_38l import HISTORY_SHA, PROBE, LoopReplay, load_history, save

PAIRS = {9487: 675, 9506: 53271, 9507: 20675}
ARMS = ("fp8", "int8")


def analyze(report, baseline, archived_fp8, ids):
    for key in ("row", "seq_len", "input_sha256", "probe_id", "points", "expert_chunk"):
        if report[key] != baseline[key]:
            raise ValueError(f"Archive metadata differs: {key}")
    rows = report["scores"]
    focus = {}
    for item, expected in zip(rows, archived_fp8, strict=True):
        pos = item["position"]
        if item["fp8"] != expected or pos != expected["target_position"]:
            raise ValueError(f"FP8 archive mismatch at {pos}")
        for arm in ARMS:
            r = item[arm]
            if (r["target_position"], r["logit_row"], r["target_id"]) != (
                pos,
                pos - 1,
                ids[pos],
            ):
                raise ValueError(f"{arm}: wrong score row at {pos}")
            gap = r["probe_logit"] - r["competitor_logit"]
            if not math.isfinite(gap) or r["gap"] != gap or r["competitor_id"] == PROBE:
                raise ValueError(f"{arm}: invalid scores at {pos}")
        if pos in PAIRS:
            a, b = item["fp8"], item["int8"]
            if any(item[arm]["competitor_id"] != PAIRS[pos] for arm in ARMS):
                raise ValueError(f"Wrong or different competitor at {pos}")
            focus[pos] = {
                "competitor_id": PAIRS[pos],
                **{
                    arm: {
                        k: item[arm][k]
                        for k in ("rank", "probe_logit", "competitor_logit", "gap")
                    }
                    for arm in ARMS
                },
                "delta_probe": b["probe_logit"] - a["probe_logit"],
                "delta_competitor": b["competitor_logit"] - a["competitor_logit"],
                "delta_gap": b["gap"] - a["gap"],
            }
    window = [r for r in rows if 9506 <= r["position"] <= 9537]
    if len(window) != 32 or set(focus) != set(PAIRS):
        raise ValueError("Incomplete generic score window")
    summary = {}
    for arm in ARMS:
        wins = [r["position"] for r in window if r[arm]["gap"] > 0]
        summary[arm] = {
            "strict_top1": len(wins),
            "first_strict_top1": next(iter(wins), None),
            "ties": sum(r[arm]["gap"] == 0 for r in window),
            "mean_gap": sum(r[arm]["gap"] for r in window) / len(window),
        }
    return focus, summary


def effective_reader(path):
    reader = SafetensorsReader(path)
    norm = reader.get_raw("model.norm.weight").bfloat16()
    tokens = [PROBE, *PAIRS.values()]
    heads = reader.get_rows("lm_head.weight", tokens).bfloat16()
    if not torch.isfinite(norm).all() or not torch.isfinite(heads).all():
        raise ValueError(f"Non-finite readout weights: {path}")
    return reader, norm, dict(zip(tokens, heads, strict=True))


def cross_logits(hidden, norm, eps, reader, device, start, rms_norm):
    # Preserve the archived 96-row and full-vocabulary GEMM shape and BF16 rounding.
    x = rms_norm(hidden.to(device), norm.to(device), eps)[0]
    head = reader.get_raw("lm_head.weight")[: reader.config["vocab_size"]]
    logits = F.linear(x, head.to(device=device, dtype=torch.bfloat16))
    return {
        pos: [float(logits[pos - start, tok]) for tok in (PROBE, other)]
        for pos, other in PAIRS.items()
    }


def gap(pair):
    return pair[0] - pair[1]


def split(focus, own, new_norm, new_readout):
    out = {}
    for pos, row in focus.items():
        a, b = row["fp8"], row["int8"]
        if own[pos] != [a["probe_logit"], a["competitor_logit"]]:
            raise ValueError(f"Native FP8 replay differs from archived logits at {pos}")
        g0, g1, g2, g3 = a["gap"], gap(new_norm[pos]), gap(new_readout[pos]), b["gap"]
        out[pos] = {
            "fp8_hidden_int8_norm_fp8_head": new_norm[pos],
            "fp8_hidden_int8_norm_int8_head": new_readout[pos],
            "norm_term": g1 - g0,
            "head_term": g2 - g1,
            "hidden_term": g3 - g2,
            "total_int8_minus_fp8": g3 - g0,
        }
    return out


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", required=True, type=Path, help="INT8 comparison.json")
    cli.add_argument(
        "--cross-if-needed",
        action="store_true",
        help="Allow one FP8 forward when readout operands differ",
    )
    cli.add_argument("--device", type=int, default=0)
    args = cli.parse_args()
    r = json.loads(args.report.read_text())
    base_path = Path(r["fp8_report"])
    meta = json.loads(base_path.read_text())
    ids, marks = load_history(Path(meta["positions"]))
    base, archived_fp8 = read_baseline(base_path, ids, marks)
    focus, summary = analyze(r, base, archived_fp8, ids)
    for pos, row in focus.items():
        print("FOCUS_LOGITS", pos, json.dumps(row), flush=True)
    print("REPEAT_WINDOW", json.dumps(summary), flush=True)
    run = Path(tempfile.mkdtemp(prefix="readout_", dir=args.report.parent))
    result = {
        "input_sha256": HISTORY_SHA,
        "source_report": str(args.report.resolve()),
        "focus": focus,
        "repeat_window": summary,
    }
    models = [checkpoint_path(report["model_path"]) for report in (base, r)]
    (fr, fn, fh), (ir, inn, ih) = map(effective_reader, models)
    if any(fr.config[k] != ir.config[k] for k in ("hidden_size", "vocab_size")):
        raise ValueError("Hidden or vocabulary dimensions differ")
    fe, ie = (float(rd.config.get("rms_norm_eps", 1e-5)) for rd in (fr, ir))
    same_norm = fe == ie and torch.equal(fn, inn)
    same_heads = {tok: torch.equal(fh[tok], ih[tok]) for tok in fh}
    equal = {
        pos: same_norm and same_heads[PROBE] and same_heads[other]
        for pos, other in PAIRS.items()
    }
    result["parameters"] = {
        "eps": [fe, ie],
        "norm_equal": torch.equal(fn, inn),
        "head_row_equal": same_heads,
        "pair_readout_equal": equal,
    }
    print("PARAMETERS", json.dumps(result["parameters"]), flush=True)
    if all(equal.values()):
        result["status"] = "identical_pair_readouts"
    elif not args.cross_if_needed:
        result["status"] = "cross_needed"
    else:
        os.environ.setdefault("SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8", "0")
        import torch_npu

        device = torch.device(f"npu:{args.device}")
        torch.npu.set_device(device)
        replay = LoopReplay("fp8", ids, marks)
        captured = []
        run_streaming_38layer(
            models[0],
            device,
            torch.tensor(ids, dtype=torch.int32),
            0,
            38,
            1,
            base["expert_chunk"],
            None,
            loop_replay=replay,
            record_final_hidden=captured.append,
        )
        if replay.scores != archived_fp8 or len(captured) != 1:
            raise ValueError(
                "Captured FP8 replay does not reproduce the archived score window"
            )
        hidden = captured[0]
        hidden_path = run / "fp8_hidden.pt"
        torch.save(
            {
                "input_sha256": HISTORY_SHA,
                "first_logit_row": replay.start - 1,
                "hidden": hidden,
            },
            hidden_path,
        )

        def evaluate(norm, eps, reader):
            return cross_logits(
                hidden, norm, eps, reader, device, replay.start, torch_npu.npu_rms_norm
            )

        own = evaluate(fn, fe, fr)
        norm_only = own if same_norm else evaluate(inn, ie, fr)
        both = norm_only if all(same_heads.values()) else evaluate(inn, ie, ir)
        result["split"] = split(focus, own, norm_only, both)
        result["status"] = "cross_complete"
        print("CROSS", json.dumps(result["split"]), flush=True)
    save(run, "readout.json", result)
    print("STATUS", result["status"], "REPORT", run / "readout.json")


if __name__ == "__main__":
    main()
