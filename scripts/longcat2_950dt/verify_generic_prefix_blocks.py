"""Extend a native FP8 prefix in blocks, scoring every cut after the INT8 suffix."""

import argparse
import hashlib
import json
import os
import tempfile
from itertools import pairwise
from pathlib import Path

import torch
from checkpoint_paths import checkpoint_path
from verify_38layer_stream import run_streaming_38layer
from verify_generic_int8_38l import Int8Reader, read_baseline
from verify_generic_int8_suffix import Int8Suffix
from verify_generic_layer_gaps import layer_scores
from verify_generic_o_proj_38l import MODULES, load_history, save
from verify_generic_readout import PAIRS, analyze, effective_reader


def focus_rows(pairs, scores, ids, start):
    if len(scores) != len(ids) - start:
        raise ValueError("Incomplete score window")
    for pos, row in enumerate(scores, start):
        if (row["target_position"], row["logit_row"], row["target_id"]) != (
            pos,
            pos - 1,
            ids[pos],
        ):
            raise ValueError(f"Misaligned score row at {pos}")
    result = {}
    for pos, other in PAIRS.items():
        pair = pairs[str(pos)]
        row = scores[pos - start]
        if (
            row["probe_logit"] != pair["probe"]
            or pair["probe"] - pair["competitor"] != pair["gap"]
            or (
                row["competitor_id"] == other
                and row["competitor_logit"] != pair["competitor"]
            )
        ):
            raise ValueError(f"Fixed pair and vocabulary scores disagree at {pos}")
        result[str(pos)] = {
            "fixed_competitor": other,
            **pair,
            "rank": row["rank"],
            "strongest_competitor": row["competitor_id"],
            "gap_to_strongest": row["gap"],
        }
    return result


def block_deltas(cases, cuts):
    boundaries = [
        (-1, "int8"),
        *((c, f"fp8_through_L{c:02d}") for c in cuts),
        (37, "fp8"),
    ]
    rows = []
    for (prev, before), (end, after) in pairwise(boundaries):
        rows.append(
            {
                "block": ("embedding/OE + " if prev == -1 else "")
                + f"L{prev+1:02d}..L{end:02d}",
                "from": before,
                "to": after,
                "delta_gap": {
                    p: cases[after][p]["gap"] - cases[before][p]["gap"]
                    for p in map(str, PAIRS)
                },
            }
        )
    return rows


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--suffix-report",
        required=True,
        type=Path,
        help="int8_suffix_*/comparison.json",
    )
    cli.add_argument(
        "--cuts",
        type=int,
        nargs="+",
        help="Last FP8 layer at each new cut (default 11 23)",
    )
    cli.add_argument(
        "--resume-dir", type=Path, help="Resume or add cuts to a prefix_blocks_ run"
    )
    cli.add_argument("--device", type=int, default=0)
    args = cli.parse_args()
    if args.cuts and not all(0 <= c < 35 for c in args.cuts):
        cli.error(
            "Each cut must be in 0..34; the measured L35 cut is included automatically"
        )

    suffix_bytes = args.suffix_report.read_bytes()
    suffix = json.loads(suffix_bytes)
    prior = suffix["meta"]
    trace_bytes = Path(prior["layer_report"]).read_bytes()
    if (
        prior["protocol"] != "fp8_L35_all_rows_L36_merge_fp8_L37_v1"
        or hashlib.sha256(trace_bytes).hexdigest() != prior["layer_report_sha256"]
    ):
        raise ValueError(
            "Expected the validated L35 swap and its original layer report"
        )
    trace = json.loads(trace_bytes)
    comp = json.loads(Path(trace["meta"]["report"]).read_text())
    base_path = Path(comp["fp8_report"])
    ids, marks = load_history(Path(json.loads(base_path.read_text())["positions"]))
    base, archive = read_baseline(base_path, ids, marks)
    native, _ = analyze(comp, base, archive, ids)
    models = {
        a: checkpoint_path(r["model_path"]).resolve()
        for a, r in (("fp8", base), ("int8", comp))
    }
    if (
        comp["input_sha256"] != prior["history_sha256"]
        or {a: str(p) for a, p in models.items()} != prior["models"]
    ):
        raise ValueError(
            "Checkpoint paths or fixed-token history differ from the prior run"
        )
    boundary = {r["boundary"]: r["pairs"] for r in trace["layers"]}
    cases = {}
    start = marks["before"]["target_position"]
    for arm in models:
        pairs = {p: pair[arm] for p, pair in boundary["L37"].items()}
        cases[arm] = focus_rows(pairs, [r[arm] for r in comp["scores"]], ids, start)
        if any(
            cases[arm][str(p)]["gap"] != native[p][arm]["gap"]
            or suffix["focus"][str(p)][arm] != native[p][arm]["gap"]
            for p in PAIRS
        ):
            raise ValueError(f"{arm}: archived final pairs disagree")
    cases["fp8_through_L35"] = focus_rows(
        {p: row["new_pair_logits"] for p, row in suffix["focus"].items()},
        suffix["scores"],
        ids,
        start,
    )
    for p, row in cases["fp8_through_L35"].items():
        if row["gap"] != suffix["focus"][p]["fp8_prefix_int8_L36_L37"]:
            raise ValueError(f"L35 suffix anchor disagrees at {p}")

    os.environ.setdefault(
        "SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8", prior["requant_block_fp8"]
    )
    if os.environ["SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8"] != prior["requant_block_fp8"]:
        raise ValueError("FP8 reference setting differs from the swap archive")
    # A resumed boundary readout runs NPU ops before the first streamed layer.
    import sgl_kernel_npu  # noqa: F401 - register bundled CANN vendors first
    import torch_npu

    dev = torch.device(f"npu:{args.device}")
    torch.npu.set_device(dev)
    run = args.resume_dir or Path(
        tempfile.mkdtemp(prefix="prefix_blocks_", dir=args.suffix_report.parent)
    )
    meta = {
        "protocol": "fp8_prefix_int8_suffix_v1",
        "device": args.device,
        "suffix_report": str(args.suffix_report.resolve()),
        "suffix_sha256": hashlib.sha256(suffix_bytes).hexdigest(),
    }
    if args.resume_dir:
        if json.loads((run / "meta.json").read_text()) != meta:
            raise ValueError("Resume metadata differs")
    else:
        save(run, "meta.json", meta)
    plan = run / "cuts.json"
    old_cuts = json.loads(plan.read_text()) if plan.exists() else []
    cuts = sorted(set(old_cuts + (args.cuts or old_cuts or [11, 23])))
    save(run, plan.name, cuts)
    print("RUN", run, "CUTS", cuts, flush=True)

    token_ids = torch.tensor(ids, dtype=torch.int32)
    chunk = comp["expert_chunk"]
    ir = Int8Reader(models["int8"])
    if ir.preflight() != comp["scale_counts"]:
        raise ValueError("INT8 scale coverage differs")
    fr, norm, _ = effective_reader(models["fp8"])
    eps = float(fr.config.get("rms_norm_eps", 1e-5))

    def state_path(layer):
        return run / f"fp8_L{layer:02d}.pt"

    def load_boundary(layer):
        buf = torch.load(state_path(layer), weights_only=True, map_location="cpu")
        window = buf[start - 1 : marks["word_32"]["target_position"]]
        head = fr.get_raw("lm_head.weight")[: fr.config["vocab_size"]].to(
            dev, torch.bfloat16
        )
        actual = layer_scores(
            window.to(dev), norm.to(dev), head, eps, start, torch_npu.npu_rms_norm
        )
        if actual != {p: pair["fp8"] for p, pair in boundary[f"L{layer:02d}"].items()}:
            raise ValueError(
                f"L{layer:02d} restored FP8 pairs differ from the native layer trace"
            )
        return buf

    # One prefix pass on a fresh run. When refining, restore the closest earlier saved state.
    missing = [c for c in cuts if not state_path(c).exists()]
    regions = {}
    for c in missing:
        prev = max((s for s in cuts if s < c and s not in missing), default=-1)
        regions.setdefault(prev, []).append(c)

    def capture(layer, hidden):
        if layer in missing:
            path = state_path(layer)
            tmp = path.with_suffix(".tmp")
            torch.save(hidden.detach().cpu(), tmp)
            tmp.replace(path)

    for prev, targets in regions.items():
        restored = None if prev < 0 else load_boundary(prev)
        run_streaming_38layer(
            models["fp8"],
            dev,
            token_ids,
            prev + 1,
            targets[-1] + 1,
            1,
            chunk,
            None,
            initial_hidden=restored,
            record_layer_hidden=capture,
        )

    for c in cuts:
        name = f"fp8_through_L{c:02d}"
        path = run / f"cut_L{c:02d}.json"
        if path.exists():
            data = json.loads(path.read_text())
        else:
            state = load_boundary(c)
            scorer = Int8Suffix("int8", ids, marks)
            scorer.modules = MODULES[2 * (c + 1) :]
            run_streaming_38layer(
                models["int8"],
                dev,
                token_ids,
                c + 1,
                38,
                1,
                chunk,
                None,
                initial_hidden=state,
                int8_reader=ir,
                loop_replay=scorer,
            )
            data = {"cut": c, "pairs": scorer.pairs, "scores": scorer.scores}
        if data["cut"] != c:
            raise ValueError(f"Wrong cut in {path}")
        cases[name] = focus_rows(data["pairs"], data["scores"], ids, start)
        if not path.exists():
            save(run, path.name, data)
        print("CUT", c, json.dumps(cases[name]), flush=True)
    blocks = block_deltas(cases, [*cuts, 35])
    for row in blocks:
        print("BLOCK", json.dumps(row), flush=True)
    save(
        run,
        "comparison.json",
        {"meta": meta, "cuts": cuts, "cases": cases, "blocks": blocks},
    )
    print("REPORT", run / "comparison.json", flush=True)


if __name__ == "__main__":
    main()
