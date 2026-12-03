"""Read the same token pairs at the embedding and all 38 GPQA 71 layer boundaries."""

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
from verify_generic_int8_38l import Int8Reader, Int8Window, read_baseline
from verify_generic_o_proj_38l import PROBE, LoopReplay, load_history, save
from verify_generic_readout import ARMS, PAIRS, analyze, effective_reader


def layer_scores(window, norm, head, eps, start, rms_norm):
    # Keep the scorer's original row count and full vocabulary GEMM shape.
    normed = rms_norm(window, norm, eps)[0]
    logits = F.linear(normed, head)
    result = {}
    for pos, other in PAIRS.items():
        row = logits[pos - start]
        probe, competitor = float(row[PROBE]), float(row[other])
        if not math.isfinite(probe - competitor):
            raise ValueError(f"Nonfinite pair gap at {pos}")
        result[str(pos)] = {
            "probe": probe,
            "competitor": competitor,
            "gap": probe - competitor,
        }
    return result


def check_final(trace, focus, arm):
    if len(trace) != 39:
        raise ValueError(f"{arm}: expected embedding and 38 layer outputs")
    for pos, row in focus.items():
        actual = trace[-1][str(pos)]
        ref = row[arm]
        if (actual["probe"], actual["competitor"]) != (
            ref["probe_logit"],
            ref["competitor_logit"],
        ):
            raise ValueError(
                f"{arm}: L37 pair logits differ from archive at {pos}: {actual} vs {ref}"
            )


def compare_layers(fp8, int8):
    rows = []
    for index, (a, b) in enumerate(zip(fp8, int8, strict=True)):
        pairs = {}
        for pos in map(str, PAIRS):
            delta = b[pos]["gap"] - a[pos]["gap"]
            change = delta - rows[-1]["pairs"][pos]["delta_gap"] if rows else None
            pairs[pos] = {
                "fp8": a[pos],
                "int8": b[pos],
                "delta_gap": delta,
                "change_in_delta_gap": change,
            }
        rows.append(
            {
                "boundary": "embedding" if index == 0 else f"L{index-1:02}",
                "pairs": pairs,
            }
        )
    return rows


def run_arm(arm, paths, ids, marks, report, fr, norm, eps, focus, device, rms_norm):
    reader = None
    replay = LoopReplay(arm, ids, marks)
    if arm == "int8":
        reader = Int8Reader(paths[arm])
        if reader.preflight() != report["scale_counts"]:
            raise ValueError("INT8 scale coverage differs from archive")
        replay = Int8Window(arm, ids, marks)
    windows = []

    def capture(layer, hidden):
        if layer != len(windows) - 1:
            raise ValueError(f"{arm}: unexpected boundary {layer}")
        windows.append(
            hidden[replay.start - 1 : replay.stop - 1].detach().to("cpu", copy=True)
        )

    run_streaming_38layer(
        paths[arm],
        device,
        torch.tensor(ids, dtype=torch.int32),
        0,
        38,
        1,
        report["expert_chunk"],
        None,
        loop_replay=replay,
        int8_reader=reader,
        record_layer_hidden=capture,
    )
    if replay.scores != [row[arm] for row in report["scores"]]:
        raise ValueError(f"{arm}: native score window differs from archive")
    # Use the same FP8-checkpoint readout for both arms; the four effective rows match.
    weight = fr.get_raw("lm_head.weight")[: fr.config["vocab_size"]].to(
        device, torch.bfloat16
    )
    norm_device = norm.to(device)
    trace = [
        layer_scores(
            w.to(device),
            norm_device,
            weight,
            eps,
            replay.start,
            rms_norm,
        )
        for w in windows
    ]
    check_final(trace, focus, arm)
    return trace


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, required=True, help="INT8 comparison.json")
    cli.add_argument(
        "--resume-dir",
        type=Path,
        help="Reuse completed arms of a previous layer_gaps_ run",
    )
    cli.add_argument("--device", type=int, default=0)
    args = cli.parse_args()
    report = json.loads(args.report.read_text())
    baseline_path = Path(report["fp8_report"])
    baseline = json.loads(baseline_path.read_text())
    ids, marks = load_history(Path(baseline["positions"]))
    _, fp8 = read_baseline(baseline_path, ids, marks)
    focus, _ = analyze(report, baseline, fp8, ids)
    paths = {
        a: checkpoint_path(r["model_path"])
        for a, r in zip(ARMS, (baseline, report), strict=True)
    }
    fr, norm, heads = effective_reader(paths["fp8"])
    ir, inorm, iheads = effective_reader(paths["int8"])
    eps = float(fr.config.get("rms_norm_eps", 1e-5))
    if (
        float(ir.config.get("rms_norm_eps", 1e-5)) != eps
        or ir.config["vocab_size"] != fr.config["vocab_size"]
        or not torch.equal(norm, inorm)
        or any(not torch.equal(heads[k], iheads[k]) for k in heads)
    ):
        raise ValueError("The selected readout parameters differ between checkpoints")
    run = args.resume_dir or Path(
        tempfile.mkdtemp(prefix="layer_gaps_", dir=args.report.parent)
    )
    meta = {
        "report": str(args.report.resolve()),
        "sha256": report["input_sha256"],
        "models": {a: str(p.resolve()) for a, p in paths.items()},
        "pairs": {str(pos): other for pos, other in PAIRS.items()},
        "expert_chunk": report["expert_chunk"],
        "device": args.device,
    }
    print("RUN", run, flush=True)
    if args.resume_dir:
        previous = json.loads((run / "meta.json").read_text())
        previous["models"] = {
            arm: str(checkpoint_path(path).resolve())
            for arm, path in previous["models"].items()
        }
        if previous != meta:
            raise ValueError("Resume directory belongs to a different experiment")
    else:
        save(run, "meta.json", meta)

    os.environ.setdefault("SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8", "0")
    import torch_npu

    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    traces = {}
    for arm in ARMS:
        output = run / (arm + ".json")
        if output.exists():
            traces[arm] = json.loads(output.read_text())
            check_final(traces[arm], focus, arm)
            continue
        trace = run_arm(
            arm,
            paths,
            ids,
            marks,
            report,
            fr,
            norm,
            eps,
            focus,
            device,
            torch_npu.npu_rms_norm,
        )
        save(run, output.name, trace)
        traces[arm] = trace
        print("VERIFIED", arm, "96 archive scores, 3 final pairs", flush=True)
    rows = compare_layers(traces["fp8"], traces["int8"])
    ranked = sorted(rows[1:], key=lambda r: r["pairs"]["9507"]["change_in_delta_gap"])[
        :5
    ]
    for r in ranked:
        print("LAYER_9507", r["boundary"], json.dumps(r["pairs"]), flush=True)
    save(
        run,
        "layer_gaps.json",
        {
            "meta": meta,
            "layers": rows,
            "lowest_signed_steps_9507": [r["boundary"] for r in ranked],
        },
    )
    print("REPORT", run / "layer_gaps.json", flush=True)


if __name__ == "__main__":
    main()
