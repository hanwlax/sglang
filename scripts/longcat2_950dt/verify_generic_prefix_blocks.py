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


def read_cut(run, cut, ids, start):
    path = run / f"cut_L{cut:02d}.json"
    data = json.loads(path.read_text())
    if data["cut"] != cut:
        raise ValueError(f"Wrong cut in {path}")
    return focus_rows(data["pairs"], data["scores"], ids, start), data.get("device")


def merge_results(run, cases, cuts, ids, start, meta, *, print_cuts):
    devices = {}
    for cut in cuts:
        row, device = read_cut(run, cut, ids, start)
        cases[f"fp8_through_L{cut:02d}"] = row
        # Before parallel workers, every cut used the device recorded in meta.json.
        devices[str(cut)] = meta["device"] if device is None else device
        if print_cuts:
            print("CUT", cut, json.dumps(row), flush=True)
    blocks = block_deltas(cases, [*cuts, 35])
    for row in blocks:
        print("BLOCK", json.dumps(row), flush=True)
    save(
        run,
        "comparison.json",
        {
            "meta": meta,
            "cuts": cuts,
            "cut_devices": devices,
            "cases": cases,
            "blocks": blocks,
        },
    )
    print("REPORT", run / "comparison.json", flush=True)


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
    directories = cli.add_mutually_exclusive_group()
    directories.add_argument(
        "--resume-dir", type=Path, help="Resume or add cuts to a prefix_blocks_ run"
    )
    directories.add_argument(
        "--create-dir", type=Path, help="Initialize a fresh run here"
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--prepare-only",
        action="store_true",
        help="Save the shared FP8 boundary tensors",
    )
    mode.add_argument(
        "--score-cut",
        type=int,
        metavar="N",
        help="Score one prepared boundary on this device",
    )
    mode.add_argument(
        "--merge-only",
        action="store_true",
        help="Combine completed cut files without NPU work",
    )
    cli.add_argument("--device", type=int, default=0)
    args = cli.parse_args()
    consumer = args.score_cut is not None or args.merge_only
    if consumer and (not args.resume_dir or args.cuts):
        cli.error(
            "--score-cut and --merge-only require --resume-dir and use its saved cuts"
        )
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
    if args.create_dir:
        run = args.create_dir
        run.mkdir(exist_ok=True)
        if any(
            p.name != ".parallel.lock"
            and not (p.is_dir() and p.name.startswith("logs_"))
            for p in run.iterdir()
        ):
            raise ValueError(
                f"Refusing to initialize a nonempty experiment directory: {run}"
            )
    else:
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
        existing = json.loads((run / "meta.json").read_text())
        if consumer or args.prepare_only:
            # Parallel phases may resume on other cards. Preserve the original run identity.
            meta["device"] = existing["device"]
        if existing != meta:
            raise ValueError("Resume metadata differs")
    else:
        save(run, "meta.json", meta)
    plan = run / "cuts.json"
    if consumer:
        cuts = json.loads(plan.read_text())
    else:
        old_cuts = json.loads(plan.read_text()) if plan.exists() else []
        cuts = sorted(set(old_cuts + (args.cuts or old_cuts or [11, 23])))
        save(run, plan.name, cuts)
    print("RUN", run, "CUTS", cuts, flush=True)
    if args.merge_only:
        merge_results(run, cases, cuts, ids, start, meta, print_cuts=True)
        return
    if args.score_cut is not None:
        if args.score_cut not in cuts:
            raise ValueError(f"Requested cut {args.score_cut} is absent from {plan}")
        cuts = [args.score_cut]

    # Restored boundary readouts use the NPU before the first streamed layer.
    import sgl_kernel_npu  # noqa: F401 - register bundled CANN vendors first
    import torch_npu

    dev = torch.device(f"npu:{args.device}")
    torch.npu.set_device(dev)
    token_ids = torch.tensor(ids, dtype=torch.int32)
    chunk = comp["expert_chunk"]
    if not args.prepare_only:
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
    missing = [
        c
        for c in cuts
        if not state_path(c).exists() and not (run / f"cut_L{c:02d}.json").exists()
    ]
    if args.score_cut is not None and missing:
        raise ValueError(f"Missing prepared FP8 tensor: {state_path(args.score_cut)}")
    regions = {}
    available = [c for c in cuts if state_path(c).exists()]
    for c in missing:
        prev = max((s for s in available if s < c), default=-1)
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

    if args.prepare_only:
        print("PREPARED", run, flush=True)
        return

    for c in cuts:
        path = run / f"cut_L{c:02d}.json"
        if path.exists():
            row, _ = read_cut(run, c, ids, start)
            print("CUT", c, json.dumps(row), flush=True)
            continue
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
        row = focus_rows(scorer.pairs, scorer.scores, ids, start)
        data = {
            "cut": c,
            "device": args.device,
            "pairs": scorer.pairs,
            "scores": scorer.scores,
        }
        save(run, path.name, data)
        print("CUT", c, json.dumps(row), flush=True)
    if args.score_cut is None:
        merge_results(run, cases, cuts, ids, start, meta, print_cuts=False)


if __name__ == "__main__":
    main()
