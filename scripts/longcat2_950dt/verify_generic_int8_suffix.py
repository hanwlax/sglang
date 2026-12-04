"""Replay only INT8 L36/L37 on the saved GPQA 71 FP8 prefix."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
from checkpoint_paths import checkpoint_path
from verify_38layer_stream import run_streaming_38layer
from verify_generic_int8_38l import Int8Reader, Int8Window, read_baseline
from verify_generic_layer_gaps import layer_scores
from verify_generic_o_proj_38l import MODULES, PROBE, load_history, save
from verify_generic_readout import PAIRS, analyze, effective_reader


class Int8Suffix(Int8Window):
    modules = MODULES[-4:]

    def record_scores(self, logits):
        super().record_scores(logits)
        self.pairs = {}
        for pos, other in PAIRS.items():
            row = logits[pos - self.start]
            a, b = float(row[PROBE]), float(row[other])
            self.pairs[str(pos)] = {"probe": a, "competitor": b, "gap": a - b}


def summarize(focus, swapped, suffix):
    result = {}
    for pos, other in PAIRS.items():
        k = str(pos)
        native = focus[pos]
        first = native["fp8"]["gap"]
        second = swapped[k]["gap"]
        third = suffix.pairs[k]["gap"]
        last = native["int8"]["gap"]
        score = suffix.scores[pos - suffix.start]
        result[k] = {
            "fixed_competitor": other,
            "fp8": first,
            "fp8_prefix_int8_L36_fp8_L37": second,
            "fp8_prefix_int8_L36_L37": third,
            "int8": last,
            "change_L36": second - first,
            "change_L37": third - second,
            "change_prefix_through_L35": last - third,
            "new_pair_logits": suffix.pairs[k],
            "rank": score["rank"],
            "strongest_competitor": score["competitor_id"],
            "gap_to_strongest": score["gap"],
        }
    return result


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--swap-dir", required=True, type=Path, help="Completed l36_swap_ directory"
    )
    cli.add_argument("--device", type=int, default=0)
    args = cli.parse_args()
    root = args.swap_dir
    swap = json.loads((root / "comparison.json").read_text())
    meta = swap["meta"]
    if meta["protocol"] != "fp8_L35_all_rows_L36_merge_fp8_L37_v1":
        raise ValueError("Expected the common FP8 L35 experiment")
    trace_bytes = Path(meta["layer_report"]).read_bytes()
    if hashlib.sha256(trace_bytes).hexdigest() != meta["layer_report_sha256"]:
        raise ValueError("Layer report has changed")
    trace = json.loads(trace_bytes)
    comp = json.loads(Path(trace["meta"]["report"]).read_text())
    base_path = Path(comp["fp8_report"])
    base = json.loads(base_path.read_text())
    ids, marks = load_history(Path(base["positions"]))
    base, archive = read_baseline(base_path, ids, marks)
    focus, _ = analyze(comp, base, archive, ids)
    control = json.loads((root / "fp8_control.json").read_text())
    hybrid = json.loads((root / "whole_int8_l36.json").read_text())
    if (
        control["scores"] != archive
        or meta["history_sha256"] != comp["input_sha256"]
        or swap["native_focus"] != {str(p): f for p, f in focus.items()}
    ):
        raise ValueError(
            "FP8 control or native endpoints differ from the swap archives"
        )
    for pos in map(str, PAIRS):
        case = swap["cases"]["whole_int8_l36"][pos]
        if (
            hybrid["final_fixed"][pos] != case["final_fixed_pair"]
            or hybrid["L36"][pos]["gap"] != case["l36_gap"]
        ):
            raise ValueError(f"Whole-L36 archive mismatch at {pos}")
    os.environ.setdefault(
        "SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8", meta["requant_block_fp8"]
    )
    if os.environ["SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8"] != meta["requant_block_fp8"]:
        raise ValueError("FP8 reference setting differs from the swap archive")
    import torch_npu

    dev = torch.device(f"npu:{args.device}")
    torch.npu.set_device(dev)
    paths = {
        a: checkpoint_path(r["model_path"]).resolve()
        for a, r in (("fp8", base), ("int8", comp))
    }
    if {a: str(p) for a, p in paths.items()} != meta["models"]:
        raise ValueError("Checkpoint paths differ from the swap archive")
    ir = Int8Reader(paths["int8"])
    if ir.preflight() != comp["scale_counts"]:
        raise ValueError("Unexpected INT8 scale coverage")
    scorer = Int8Suffix("int8", ids, marks)
    rows = slice(scorer.start - 1, scorer.stop - 1)
    checkpoints = {}

    def capture(layer, hidden):
        if layer in (35, 36):
            checkpoints[layer] = hidden[rows].detach().to("cpu", copy=True)

    run = Path(tempfile.mkdtemp(prefix="int8_suffix_", dir=root))
    print("RUN", run, flush=True)
    source = torch.load(root / "fp8_l35.pt", weights_only=True, map_location="cpu")
    run_streaming_38layer(
        paths["int8"],
        dev,
        torch.tensor(ids, dtype=torch.int32),
        36,
        38,
        1,
        comp["expert_chunk"],
        None,
        initial_hidden=source,
        int8_reader=ir,
        record_layer_hidden=capture,
        loop_replay=scorer,
    )
    fr, norm, _ = effective_reader(paths["fp8"])
    head = fr.get_raw("lm_head.weight")[: fr.config["vocab_size"]].to(
        dev, torch.bfloat16
    )
    expected35 = next(r for r in trace["layers"] if r["boundary"] == "L35")["pairs"]
    for layer, expected in (
        (35, {p: v["fp8"] for p, v in expected35.items()}),
        (36, hybrid["L36"]),
    ):
        actual = layer_scores(
            checkpoints[layer].to(dev),
            norm.to(dev),
            head,
            float(fr.config.get("rms_norm_eps", 1e-5)),
            scorer.start,
            torch_npu.npu_rms_norm,
        )
        if actual != expected:
            raise ValueError(
                f"L{layer} fixed-pair logits differ from the preceding experiment"
            )
    print(
        "VERIFIED L35 and matched-input L36 pairs, 4 INT8-path o_proj calls", flush=True
    )
    result = summarize(focus, hybrid["final_fixed"], scorer)
    for pos, item in result.items():
        print("SUFFIX", pos, json.dumps(item), flush=True)
    save(
        run,
        "comparison.json",
        {
            "source": str(root.resolve()),
            "meta": meta,
            "device": args.device,
            "focus": result,
            "scores": scorer.scores,
        },
    )
    print("REPORT", run / "comparison.json", flush=True)


if __name__ == "__main__":
    main()
