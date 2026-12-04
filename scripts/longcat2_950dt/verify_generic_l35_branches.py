"""Replay L35's three BF16 merge operands on one FP8 L34 input and an INT8 suffix."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from checkpoint_paths import checkpoint_path
from verify_38layer_stream import run_streaming_38layer
from verify_generic_int8_38l import Int8Reader, read_baseline
from verify_generic_int8_suffix import Int8Suffix
from verify_generic_l35_parallel import FP8_TERMS as ARMS
from verify_generic_l36_swap import PARTS, merge
from verify_generic_layer_gaps import layer_scores
from verify_generic_o_proj_38l import load_history, save
from verify_generic_prefix_blocks import focus_rows
from verify_generic_readout import analyze, effective_reader


def file_sha(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path, expected_sha=None):
    data = path.read_bytes()
    if expected_sha and hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"Archive digest differs: {path}")
    return json.loads(data)


def load_sources(path):
    prefix = read_json(path)
    meta = prefix["meta"]
    if meta["protocol"] != "fp8_prefix_int8_suffix_v1" or 34 not in prefix["cuts"]:
        raise ValueError("Expected a completed CUT 34 prefix-block report")
    suffix = read_json(Path(meta["suffix_report"]), meta["suffix_sha256"])
    prior = suffix["meta"]
    if prior["protocol"] != "fp8_L35_all_rows_L36_merge_fp8_L37_v1":
        raise ValueError("Expected the archive with the validated FP8 L35 endpoint")
    trace = read_json(Path(prior["layer_report"]), prior["layer_report_sha256"])
    comp = read_json(Path(trace["meta"]["report"]))
    base_path = Path(comp["fp8_report"])
    ids, marks = load_history(Path(read_json(base_path)["positions"]))
    base, archive = read_baseline(base_path, ids, marks)
    analyze(comp, base, archive, ids)
    models = {
        a: checkpoint_path(r["model_path"]).resolve()
        for a, r in (("fp8", base), ("int8", comp))
    }
    if (
        prior["models"] != {a: str(p) for a, p in models.items()}
        or prior["history_sha256"] != comp["input_sha256"]
    ):
        raise ValueError("Checkpoint or token history differs from the suffix archive")
    cut_path = path.parent / "cut_L34.json"
    cut = read_json(cut_path)
    if cut["cut"] != 34:
        raise ValueError(f"Wrong cut: {cut_path}")
    controls = {
        "int8_control": (cut["pairs"], cut["scores"]),
        "fp8_control": (
            {p: row["new_pair_logits"] for p, row in suffix["focus"].items()},
            suffix["scores"],
        ),
    }
    for arm, n in (("int8_control", 34), ("fp8_control", 35)):
        recorded = focus_rows(*controls[arm], ids, marks["before"]["target_position"])
        if recorded != prefix["cases"][f"fp8_through_L{n}"]:
            raise ValueError(f"CUT {n} control differs from merged prefix report")
    identity = {
        "protocol": "fp8_L34_L35_merge_int8_L36_L37_v1",
        "prefix_report": str(path.resolve()),
        "prefix_sha256": file_sha(path),
        "cut34_sha256": file_sha(cut_path),
        "history_sha256": comp["input_sha256"],
        "models": prior["models"],
        "requant_block_fp8": prior["requant_block_fp8"],
    }
    return (
        identity,
        ids,
        marks,
        models,
        trace,
        comp,
        controls,
        Path(suffix["source"]) / "fp8_l35.pt",
    )


def load_tensor(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def check_input(hidden, model_path, ids, scorer, trace, device, rms_norm):
    reader, norm, _ = effective_reader(model_path)
    if (
        hidden.shape != (len(ids), reader.config["hidden_size"])
        or hidden.dtype != torch.bfloat16
    ):
        raise ValueError("Expected the full-sequence BF16 L34 boundary")
    expected = next(r for r in trace["layers"] if r["boundary"] == "L34")["pairs"]
    head = reader.get_raw("lm_head.weight")[: reader.config["vocab_size"]].to(
        device, torch.bfloat16
    )
    actual = layer_scores(
        hidden[scorer.start - 1 : scorer.stop - 1].to(device),
        norm.to(device),
        head,
        float(reader.config.get("rms_norm_eps", 1e-5)),
        scorer.start,
        rms_norm,
    )
    if actual != {p: pair["fp8"] for p, pair in expected.items()}:
        raise ValueError("FP8 L34 input readout differs from its original layer trace")


def capture(arm, stream, hidden, run, prior_fp8_output):
    digests = {}

    def record(layer, post, dense, moe, live):
        if layer != 35 or digests:
            raise ValueError(f"Unexpected {arm} capture at L{layer}")
        if not torch.equal((post + dense) + moe, live):
            raise ValueError(f"Reconstructed {arm} L35 output differs from live")
        if arm == "fp8" and prior_fp8_output.exists():
            if not torch.equal(live.cpu(), load_tensor(prior_fp8_output)):
                raise ValueError(
                    "Full FP8 L35 replay differs from the archived CUT 35 input"
                )
            print("VERIFIED full-sequence FP8 L35 output", flush=True)
        for part, tensor in zip(PARTS, (post, dense, moe), strict=True):
            if tensor.shape != hidden.shape or tensor.dtype != torch.bfloat16:
                raise ValueError(f"Wrong shape or dtype in L35 {arm} {part}")
            path = run / f"{arm}_{part}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save(tensor.detach().cpu(), tmp)
            tmp.replace(path)
            digests[path.name] = file_sha(path)

    stream(arm, 35, 36, hidden, record_merge=record)
    if len(digests) != len(PARTS):
        raise ValueError(f"Incomplete capture of {arm} merge operands")
    return digests


def validate_result(result, arm, prepared_sha, controls, ids, start):
    if (result["arm"], result["fp8_terms"], result["prepared_sha256"]) != (
        arm,
        list(ARMS[arm]),
        prepared_sha,
    ):
        raise ValueError(f"Wrong operands or prepared run for {arm}")
    if focus_rows(result["pairs"], result["scores"], ids, start) != result["focus"]:
        raise ValueError(f"Inconsistent fixed pairs or scores for {arm}")
    if arm in controls and (result["pairs"], result["scores"]) != controls[arm]:
        raise ValueError(
            f"{arm} disagrees with the three archived pairs or 96 score rows"
        )


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prefix-report", type=Path, required=True)
    cli.add_argument("--run-dir", type=Path, required=True)
    cli.add_argument("--device", type=int, default=0)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--arm", choices=tuple(ARMS))
    args = cli.parse_args()
    path, run, arm = args.prefix_report.resolve(), args.run_dir, args.arm
    identity, ids, marks, models, trace, comp, controls, prior_fp8_output = (
        load_sources(path)
    )
    os.environ.setdefault(
        "SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8", identity["requant_block_fp8"]
    )
    if (
        os.environ["SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8"]
        != identity["requant_block_fp8"]
    ):
        raise ValueError("Requant setting differs from the archived run")
    run.mkdir(exist_ok=True)
    manifest = run / "meta.json"
    boundary = path.parent / "fp8_L34.pt"
    if manifest.is_file():
        prepared = read_json(manifest)
        if any(prepared[k] != value for k, value in identity.items()):
            raise ValueError("Prepared operands belong to a different experiment")
        digests = prepared["operands"]
        if set(digests) != {f"{a}_{k}.pt" for a in models for k in PARTS}:
            raise ValueError("Incomplete prepared operand manifest")
        if args.prepare:
            if file_sha(boundary) != prepared["input_sha256"] or any(
                file_sha(run / n) != h for n, h in digests.items()
            ):
                raise ValueError("Cached L34 input or prepared operands changed")
            print("REUSED", manifest, flush=True)
            return
    elif not args.prepare:
        raise ValueError(f"Run --prepare before scoring: {manifest}")

    scorer = Int8Suffix("int8", ids, marks)
    if arm:
        prepared_sha = file_sha(manifest)
        result_path = run / f"arm_{arm}.json"
        if result_path.is_file():
            validate_result(
                read_json(result_path), arm, prepared_sha, controls, ids, scorer.start
            )
            print("REUSED", result_path, flush=True)
            return

    import sgl_kernel_npu  # noqa: F401 - register CANN vendors before NPU initialization
    import torch_npu

    dev = torch.device(f"npu:{args.device}")
    torch.npu.set_device(dev)
    ir = Int8Reader(models["int8"])
    if ir.preflight() != comp["scale_counts"]:
        raise ValueError("INT8 scale coverage differs from the archive")
    tokens = torch.tensor(ids, dtype=torch.int32)

    def stream(which, start, stop, hidden, **kwargs):
        run_streaming_38layer(
            models[which],
            dev,
            tokens,
            start,
            stop,
            1,
            comp["expert_chunk"],
            None,
            initial_hidden=hidden,
            int8_reader=ir if which == "int8" else None,
            **kwargs,
        )

    if args.prepare:
        identity["input_sha256"] = file_sha(boundary)
        hidden = load_tensor(boundary)
        check_input(
            hidden, models["fp8"], ids, scorer, trace, dev, torch_npu.npu_rms_norm
        )
        operands = {}
        for fmt in models:
            operands.update(capture(fmt, stream, hidden, run, prior_fp8_output))
        save(run, manifest.name, {**identity, "operands": operands})
        print("PREPARED", manifest, flush=True)
        return

    terms = {"fp8": {}, "int8": {}}
    for part in PARTS:
        fmt = "fp8" if part in ARMS[arm] else "int8"
        tensor = run / f"{fmt}_{part}.pt"
        if file_sha(tensor) != digests[tensor.name]:
            raise ValueError(f"Prepared operand changed: {tensor}")
        terms[fmt][part] = load_tensor(tensor)
    patched = merge(terms, terms["int8"], dev).cpu()
    del terms
    stream("int8", 36, 38, patched, loop_replay=scorer)
    result = {
        "arm": arm,
        "device": args.device,
        "fp8_terms": list(ARMS[arm]),
        "prepared_sha256": prepared_sha,
        "pairs": scorer.pairs,
        "scores": scorer.scores,
        "focus": focus_rows(scorer.pairs, scorer.scores, ids, scorer.start),
    }
    validate_result(result, arm, prepared_sha, controls, ids, scorer.start)
    save(run, result_path.name, result)
    print("L35_ARM", arm, json.dumps(result["focus"]), flush=True)


if __name__ == "__main__":
    main()
