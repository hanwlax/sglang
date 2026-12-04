"""GPQA #71: swap L36 merge operands on a common FP8 L35 residual, then run FP8 L37."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
from checkpoint_paths import checkpoint_path
from verify_38layer_stream import run_streaming_38layer
from verify_generic_int8_38l import Int8Reader, read_baseline
from verify_generic_layer_gaps import layer_scores
from verify_generic_o_proj_38l import MODULES, PROBE, LoopReplay, load_history, save
from verify_generic_readout import PAIRS, analyze, effective_reader

PARTS = ("post_attn1_residual", "dense1", "moe_with_identity")
CASES = {"fp8_control": (), **{k: (k,) for k in PARTS}, "whole_int8_l36": PARTS}


class LastLayer(LoopReplay):
    modules = MODULES[-2:]

    def record_scores(self, logits):
        super().record_scores(logits)
        self.fixed = {}
        for pos, other in PAIRS.items():
            row = logits[pos - self.start]
            self.fixed[str(pos)] = {
                "probe": float(row[PROBE]),
                "competitor": float(row[other]),
                "gap": float(row[PROBE] - row[other]),
            }


def merge(terms, use_int8, device):
    # Match the two BF16 additions and their order in the streamed layer.
    post, dense, moe = [
        terms["int8" if name in use_int8 else "fp8"][name].to(device) for name in PARTS
    ]
    return (post + dense) + moe


def capture_terms(stream, arm, hidden, reader, device):
    terms = {}
    live_output = None

    def capture(layer, post, dense, moe, output):
        nonlocal live_output
        if layer != 36 or terms:
            raise ValueError(f"{arm}: unexpected capture at L{layer}")
        for key, value in zip(PARTS, (post, dense, moe), strict=True):
            if value.shape != hidden.shape or value.dtype != torch.bfloat16:
                raise ValueError(f"{arm}: unexpected {key} dimensions or dtype")
            terms[key] = value.detach().cpu()
        live_output = output.detach().cpu()

    stream(arm, 36, 37, initial_hidden=hidden, int8_reader=reader, record_merge=capture)
    if set(terms) != set(PARTS):
        raise ValueError(f"{arm}: incomplete L36 capture")
    rebuilt = merge({arm: terms}, PARTS if arm == "int8" else (), device)
    if not torch.equal(rebuilt.cpu(), live_output):
        raise ValueError(f"{arm}: reconstructed L36 output differs from live")
    return terms


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--layer-report", required=True, type=Path, help="layer_gaps.json")
    cli.add_argument("--device", type=int, default=0)
    cli.add_argument("--resume-dir", type=Path, help="An existing l36_swap_ directory")
    args = cli.parse_args()

    trace_bytes = args.layer_report.read_bytes()
    trace = json.loads(trace_bytes)
    source = Path(trace["meta"]["report"])
    comparison = json.loads(source.read_text())
    fp8_report = Path(comparison["fp8_report"])
    baseline = json.loads(fp8_report.read_text())
    ids, marks = load_history(Path(baseline["positions"]))
    baseline, archive = read_baseline(fp8_report, ids, marks)
    focus, _ = analyze(comparison, baseline, archive, ids)
    models = {
        arm: checkpoint_path(r["model_path"]).resolve()
        for arm, r in (("fp8", baseline), ("int8", comparison))
    }
    if (
        trace["meta"]["sha256"] != comparison["input_sha256"]
        or trace["meta"]["expert_chunk"] != comparison["expert_chunk"]
        or {a: checkpoint_path(p).resolve() for a, p in trace["meta"]["models"].items()}
        != models
    ):
        raise ValueError(
            "Boundary and endpoint reports describe different inputs or models"
        )
    layers = {r["boundary"]: r["pairs"] for r in trace["layers"]}
    for pos in PAIRS:
        for arm in models:
            pair = layers["L37"][str(pos)][arm]
            if (pair["probe"], pair["competitor"]) != (
                focus[pos][arm]["probe_logit"],
                focus[pos][arm]["competitor_logit"],
            ):
                raise ValueError(f"L37 {arm} pair at {pos} differs between reports")
    os.environ.setdefault("SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8", "0")
    # A resumed boundary readout runs NPU ops before the first streamed layer.
    import sgl_kernel_npu  # noqa: F401 - register bundled CANN vendors first
    import torch_npu

    dev = torch.device(f"npu:{args.device}")
    torch.npu.set_device(dev)
    run = args.resume_dir or Path(
        tempfile.mkdtemp(prefix="l36_swap_", dir=args.layer_report.parent)
    )
    meta = {
        "protocol": "fp8_L35_all_rows_L36_merge_fp8_L37_v1",
        "layer_report": str(args.layer_report.resolve()),
        "layer_report_sha256": hashlib.sha256(trace_bytes).hexdigest(),
        "history_sha256": comparison["input_sha256"],
        "models": {a: str(p) for a, p in models.items()},
        "device": args.device,
        "requant_block_fp8": os.environ["SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8"],
    }
    if args.resume_dir:
        if json.loads((run / "meta.json").read_text()) != meta:
            raise ValueError(
                "Resume directory belongs to a different run configuration"
            )
    else:
        save(run, "meta.json", meta)
    print("RUN", run, flush=True)
    token_ids = torch.tensor(ids, dtype=torch.int32)

    def stream(arm, start, stop, **kwargs):
        return run_streaming_38layer(
            models[arm],
            dev,
            token_ids,
            start,
            stop,
            1,
            comparison["expert_chunk"],
            None,
            **kwargs,
        )

    reader, norm, _ = effective_reader(models["fp8"])
    eps = float(reader.config.get("rms_norm_eps", 1e-5))
    start = marks["before"]["target_position"]
    stop = marks["word_32"]["target_position"] + 1

    def read_boundary(hidden):
        head = reader.get_raw("lm_head.weight")[: reader.config["vocab_size"]].to(
            dev, torch.bfloat16
        )
        return layer_scores(
            hidden[start - 1 : stop - 1].to(dev),
            norm.to(dev),
            head,
            eps,
            start,
            torch_npu.npu_rms_norm,
        )

    def verify_boundary(layer, hidden):
        expected = {str(p): layers[layer][str(p)]["fp8"] for p in PAIRS}
        if read_boundary(hidden) != expected:
            raise ValueError(f"FP8 {layer} fixed-pair control differs from archive")

    checkpoint = run / "fp8_l35.pt"
    if checkpoint.exists():
        hidden = torch.load(checkpoint, map_location="cpu", weights_only=True)
        verify_boundary("L35", hidden)
    else:
        hidden = None

        def capture_l35(layer, output):
            nonlocal hidden
            if layer == 35:
                hidden = output.detach().cpu()

        stream("fp8", 0, 36, record_layer_hidden=capture_l35)
        if hidden is None:
            raise ValueError("Missing L35 residual")
        verify_boundary("L35", hidden)
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(hidden, tmp)
        tmp.replace(checkpoint)
    ir = Int8Reader(models["int8"])
    if ir.preflight() != comparison["scale_counts"]:
        raise ValueError("INT8 scale coverage differs from native run")
    terms = {
        a: capture_terms(stream, a, hidden, rd, dev)
        for a, rd in (("fp8", None), ("int8", ir))
    }
    del hidden, ir
    results = {}
    for case, use_int8 in CASES.items():
        result_file = run / f"{case}.json"
        if result_file.exists():
            result = json.loads(result_file.read_text())
        else:
            patched = merge(terms, use_int8, dev).cpu()
            lens = read_boundary(patched)
            scorer = LastLayer("fp8", ids, marks)
            stream("fp8", 37, 38, initial_hidden=patched, loop_replay=scorer)
            result = {
                "int8_terms": use_int8,
                "L36": lens,
                "final_fixed": scorer.fixed,
                "scores": scorer.scores,
            }
        if case == "fp8_control":
            if result["scores"] != archive or any(
                result["L36"][str(p)] != layers["L36"][str(p)]["fp8"]
                or result["final_fixed"][str(p)] != layers["L37"][str(p)]["fp8"]
                for p in PAIRS
            ):
                raise ValueError(
                    "FP8 control differs from the archived L36/L37 pairs or 96 final scores"
                )
            print("VERIFIED FP8 L35/L36/L37 pairs and 96 scores", flush=True)
        focus_case = {}
        for pos, other in PAIRS.items():
            k = str(pos)
            score = result["scores"][pos - start]
            fixed = result["final_fixed"][k]
            focus_case[k] = {
                "fixed_competitor": other,
                "l36_gap": result["L36"][k]["gap"],
                "final_fixed_pair": fixed,
                "delta_gap_vs_fp8": fixed["gap"] - focus[pos]["fp8"]["gap"],
                "rank": score["rank"],
                "strongest_competitor": score["competitor_id"],
                "gap_to_strongest_competitor": score["gap"],
            }
        if not result_file.exists():
            save(run, result_file.name, result)
        results[case] = focus_case
        print("SWAP", case, json.dumps(focus_case), flush=True)
    save(
        run, "comparison.json", {"meta": meta, "native_focus": focus, "cases": results}
    )
    print("REPORT", run / "comparison.json", flush=True)


if __name__ == "__main__":
    main()
