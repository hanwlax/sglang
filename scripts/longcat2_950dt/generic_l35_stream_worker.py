"""Greedy GPQA #71 continuation using full-prefix, single-NPU FP8 layer streaming."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from time import monotonic

import torch
from verify_cpu_ref import SafetensorsReader
from verify_generic_l35_free_decode import ARMS, STARTS, run_stats
from verify_generic_l35_published_up import REFERENCE
from verify_generic_o_proj_38l import (
    HISTORY_SHA,
    MODULES,
    PROBE,
    LoopReplay,
    digest,
    load_history,
    save,
)

INDEX = "model.safetensors.index.json"


def tensor_sha(tensor):
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def load_inputs(report_path, arm):
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    meta = report["meta"]
    history, _ = load_history(Path(meta["positions"]))
    original = Path(meta["archived_model"]).resolve(strict=True)
    view = report_path.parent / "model"
    ref = json.loads(REFERENCE.read_bytes())
    key = ref["tensor_key"]
    if (
        meta["history_sha256"] != HISTORY_SHA
        or meta["tensor_key"] != key
        or meta["reference_revision"] != ref["revision"]
        or meta["weight_sha256"]["published_up"] != ref["tensor_sha256"]
        or meta["weight_sha256"]["archived_fp8"] == ref["tensor_sha256"]
        or set(report["arms"]) != set(ARMS)
    ):
        raise ValueError("Expected the archived GPQA 71 published-up replay")
    model = original if arm == "archived_fp8" else view
    rd = SafetensorsReader(model)
    if model == view:
        # This indexed reader can use the existing offline overlay directly.
        mapping = dict(json.loads((original / INDEX).read_bytes())["weight_map"])
        mapping[key] = "published-l35-up.safetensors"
        if mapping != rd.weight_map or not (view / "config.json").samefile(
            original / "config.json"
        ):
            raise ValueError("Offline overlay differs beyond the intended L35 tensor")
        for name in set(mapping.values()) - {mapping[key]}:
            if not (view / name).samefile(original / name):
                raise ValueError(f"Unshared shard in the offline overlay: {name}")
    weight = rd.get_raw(key)
    if (
        weight.dtype != torch.float8_e4m3fn
        or list(weight.shape) != ref["shape"]
        or tensor_sha(weight) != meta["weight_sha256"][arm]
        or tensor_sha(rd.get_raw(key + "_scale_inv")) != meta["scale_sha256"]
    ):
        raise ValueError(f"L35 {arm} weight or scale differs from the verified replay")
    cfg = rd.config
    if int(cfg.get("num_hidden_layers") or cfg["num_layers"]) != 38:
        raise ValueError("A full 38-layer checkpoint is required")
    eos_cfg = original / "generation_config.json"
    eos = (
        json.loads(eos_cfg.read_bytes()).get("eos_token_id")
        if eos_cfg.exists()
        else None
    )
    if eos is None:
        eos = cfg["eos_token_id"]
    eos = [eos] if type(eos) is int else eos
    if not eos or any(
        type(x) is not int or not 0 <= x < cfg["vocab_size"] for x in eos
    ):
        raise ValueError("Expected configured EOS token IDs")
    rows = report["arms"][arm]["scores"]
    if (
        report["arms"][arm]["arm"] != arm
        or len(rows) != 96
        or any(
            (r["target_position"], r["target_id"], r["logit_row"])
            != (p, history[p], p - 1)
            for p, r in enumerate(rows, 9442)
        )
    ):
        raise ValueError("Archived score rows are incomplete or misaligned")
    return (
        meta,
        hashlib.sha256(report_bytes).hexdigest(),
        model,
        history,
        {r["target_position"]: r for r in rows},
        set(eos),
    )


class LastRow(LoopReplay):
    def __init__(self, position, start_layer):
        self.arm = "fp8"
        self.modules = MODULES[2 * start_layer :]
        self.executed = []
        self.start, self.stop = position, position + 1
        self.row = None

    def record_scores(self, logits):
        if (
            self.executed != self.modules
            or logits.ndim != 2
            or logits.shape[0] != 1
            or logits.shape[1] <= PROBE
            or not torch.isfinite(logits).all()
        ):
            raise ValueError(
                "Incomplete native FP8 projections or invalid last-row logits"
            )
        scores = logits[0]
        winner = int(scores.argmax())
        probe = scores[PROBE]
        rank = 1 + int((scores > probe).sum())
        last_tied = int((scores >= probe).sum())
        others = scores.clone()
        others[PROBE] = -torch.inf
        competitor = int(others.argmax())
        self.row = {
            "token_id": winner,
            "probe_logit": float(probe),
            "competitor_id": competitor,
            "competitor_logit": float(others[competitor]),
            "gap": float(probe - others[competitor]),
            "rank": rank,
            "last_tied_rank": last_tied,
        }


def boundary_identity(meta, replay_sha, ids):
    return {
        "basis": "fresh_exact_prefix_through_L34_v1",
        "model": meta["archived_model"],
        "replay_sha256": replay_sha,
        "input_sha256": digest(ids),
        "length": len(ids),
        "requant_block_fp8": meta["requant_block_fp8"],
        "expert_chunk": meta["expert_chunk"],
    }


def read_boundary(path, common):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    h = saved["hidden"]
    if (
        common != saved["identity"]
        or h.dtype != torch.bfloat16
        or tuple(h.shape) != (common["length"], 8192)
        or tensor_sha(h) != saved["sha256"]
    ):
        raise ValueError(f"Invalid shared L34 boundary: {path}")
    print("REUSE_EXACT_PREFIX_L34", common["length"], path, flush=True)
    return h, saved["cpu_reference_warn"]


def initial_boundary(out, meta, replay_sha, device, ids):
    """Compute L00..L34 once at the actual request shape and share it across arms."""
    from verify_38layer_stream import run_streaming_38layer

    common = boundary_identity(meta, replay_sha, ids)
    directory = out / ("L34_" + digest(common))
    directory.mkdir(exist_ok=True)
    path = directory / "boundary.pt"
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            return read_boundary(path, common)
        hidden = None

        def last(layer, values):
            nonlocal hidden
            if layer == 34:
                hidden = values.detach().cpu()

        print("BUILD_EXACT_PREFIX_L34", len(ids), path, flush=True)
        warn = run_streaming_38layer(
            Path(meta["archived_model"]),
            device,
            torch.tensor(ids, dtype=torch.int32),
            0,
            35,
            1,
            meta["expert_chunk"],
            None,
            record_layer_hidden=last,
        )
        if (
            hidden is None
            or hidden.dtype != torch.bfloat16
            or tuple(hidden.shape) != (len(ids), 8192)
        ):
            raise ValueError("Missing complete L34 output")
        saved = {
            "identity": common,
            "hidden": hidden,
            "sha256": tensor_sha(hidden),
            "cpu_reference_warn": bool(warn),
        }
        with tempfile.NamedTemporaryFile(dir=directory) as tmp:
            torch.save(saved, tmp)
            tmp.flush()
            os.link(tmp.name, path)
        return hidden, bool(warn)


def winner(row):
    """Match torch.argmax's lowest vocabulary index at a tie."""
    if row["gap"] == 0:
        return min(PROBE, row["competitor_id"])
    return PROBE if row["gap"] > 0 else row["competitor_id"]


def archive_comparison(ids, rows, tokens, score):
    position = len(tokens)
    if position not in rows or tokens != ids[:position]:
        return None
    old = rows[position]
    old_token = winner(old)
    return {
        "token_id": old_token,
        "gap": old["gap"],
        "rank": old["rank"],
        "agrees_greedy": score["token_id"] == old_token,
        "delta_gap": score["gap"] - old["gap"],
    }


def validate_saved(state, ids, rows, eos):
    start = state["protocol"]["start"]
    limit = state["protocol"]["max_new_tokens"]
    tokens = ids[:start].copy()
    steps = state["steps"]
    if len(steps) > limit or state["output_ids"] != [s["token_id"] for s in steps]:
        raise ValueError("Inconsistent saved greedy trajectory")
    for i, row in enumerate(steps):
        gap = row["gap"]
        if (
            row["target_position"] != len(tokens)
            or row["prefix_sha256"] != digest(tokens)
            or row["token_id"] != winner(row)
            or type(row["competitor_id"]) is not int
            or row["competitor_id"] < 0
            or row["competitor_id"] == PROBE
            or not math.isfinite(gap)
            or gap != row["probe_logit"] - row["competitor_logit"]
            or not 1 <= row["rank"] <= row["last_tied_rank"]
            or (gap < 0) != (row["rank"] > 1)
            or (gap > 0) != (row["last_tied_rank"] == 1)
            or row["archive"] != archive_comparison(ids, rows, tokens, row)
            or (row["token_id"] in eos and i + 1 != len(steps))
        ):
            raise ValueError("Saved greedy step inconsistent with regenerated prefix")
        tokens.append(row["token_id"])
    finish = state["finish"]
    if finish != "running":
        output = state["output_ids"]
        if not output or (finish == "length" and len(steps) != limit):
            raise ValueError("Saved result has an incomplete trajectory")
        if finish != ("eos" if output[-1] in eos else "length"):
            raise ValueError("Saved result has an inconsistent stop reason")
        expected = run_stats(ids[:start], output, finish)
        if any(state.get(k) != v for k, v in expected.items()):
            raise ValueError("Saved repeat statistics disagree with generated tokens")
    return tokens


def generate(*, ids, rows, protocol, eos, out, forward, extend_from=None):
    limit = protocol["max_new_tokens"]
    state = {"protocol": protocol, "steps": [], "output_ids": [], "finish": "running"}
    if out.exists():
        state = json.loads(out.read_bytes())
        if state["protocol"] != protocol:
            raise ValueError(f"Existing result has a different protocol: {out}")
    if extend_from is not None:
        source = extend_from.resolve(strict=True)
        if out.exists() and source.samefile(out):
            raise ValueError("Use a separate output directory for the extension")
        data = source.read_bytes()
        old = json.loads(data)
        old_limit = old["protocol"]["max_new_tokens"]
        if (
            type(old_limit) is not int
            or not 0 < old_limit < limit
            or old["protocol"] != {**protocol, "max_new_tokens": old_limit}
            or old["finish"] not in ("length", "eos")
        ):
            raise ValueError(
                f"Expected a completed shorter run with the same protocol: {source}"
            )
        validate_saved(old, ids, rows, eos)
        n = len(old["steps"])
        provenance = {
            "path": str(source),
            "sha256": hashlib.sha256(data).hexdigest(),
            "steps": n,
        }
        if out.exists():
            if (
                state.get("extended_from") != provenance
                or state["steps"][:n] != old["steps"]
            ):
                raise ValueError(
                    f"Existing continuation differs from its source: {source}"
                )
        else:
            state.update(
                steps=old["steps"],
                output_ids=old["output_ids"],
                extended_from=provenance,
            )
            save(out.parent, out.name, state)
        print(
            "EXTEND", protocol["arm"], "reused_steps", n, "source", source, flush=True
        )
    tokens = validate_saved(state, ids, rows, eos)
    steps = state["steps"]
    while len(steps) < limit and (not steps or steps[-1]["token_id"] not in eos):
        position = len(tokens)
        t = monotonic()
        score = forward(tokens)
        if (
            score["token_id"] != winner(score)
            or not math.isfinite(score["gap"])
            or score["gap"] != score["probe_logit"] - score["competitor_logit"]
        ):
            raise ValueError(f"Greedy token and score disagree at {position}")
        step = dict(
            **score,
            target_position=position,
            prefix_sha256=digest(tokens),
            archive=archive_comparison(ids, rows, tokens, score),
            elapsed_s=round(monotonic() - t, 2),
        )
        steps.append(step)
        tokens.append(score["token_id"])
        state["output_ids"].append(score["token_id"])
        save(out.parent, out.name, state)
        print("STREAM_GREEDY_STEP", protocol["arm"], json.dumps(step), flush=True)
    output = state["output_ids"]
    state["finish"] = "eos" if output[-1] in eos else "length"
    state.update(run_stats(ids[: protocol["start"]], output, state["finish"]))
    save(out.parent, out.name, state)
    return state


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay-report", type=Path, required=True)
    cli.add_argument("--run-dir", type=Path, required=True)
    cli.add_argument(
        "--extend-from", type=Path, help="Directory of a completed shorter run"
    )
    cli.add_argument("--arm", choices=ARMS, required=True)
    cli.add_argument("--start", type=int, choices=STARTS, required=True)
    cli.add_argument("--max-new-tokens", type=int, required=True)
    cli.add_argument("--device", type=int, required=True)
    args = cli.parse_args()
    if args.max_new_tokens < 1 or args.device < 0:
        cli.error("Specify a positive generation budget and a nonnegative device")
    report = args.replay_report.resolve(strict=True)
    meta, replay_sha, model, ids, rows, eos = load_inputs(report, args.arm)
    env = "SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8"
    if (
        os.environ.setdefault(env, meta["requant_block_fp8"])
        != meta["requant_block_fp8"]
    ):
        raise ValueError("FP8 requant setting differs from the source replay")
    import sgl_kernel_npu  # noqa: F401 - register ops before NPU initialization
    import torch_npu  # noqa: F401
    from verify_38layer_stream import run_streaming_38layer

    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    protocol = {
        "version": "single_node_full_prefix_greedy_v1",
        "arm": args.arm,
        "start": args.start,
        "max_new_tokens": args.max_new_tokens,
        "replay_sha256": replay_sha,
        "prefix_sha256": digest(ids[: args.start]),
        "history_sha256": HISTORY_SHA,
        "model": str(model),
        "expert_chunk": meta["expert_chunk"],
        "eos_token_ids": sorted(eos),
        "requant_block_fp8": meta["requant_block_fp8"],
    }
    out = run / f"{args.arm}_{args.start}.json"

    @torch.inference_mode()
    def forward(prefix):
        h, start_layer, prefix_warn = None, 0, False
        if len(prefix) == args.start:
            h, prefix_warn = initial_boundary(run, meta, replay_sha, device, prefix)
            start_layer = 35
        scorer = LastRow(len(prefix), start_layer)
        warn = run_streaming_38layer(
            model,
            device,
            torch.tensor(prefix, dtype=torch.int32),
            start_layer,
            38,
            1,
            meta["expert_chunk"],
            None,
            loop_replay=scorer,
            initial_hidden=h,
        )
        if scorer.row is None:
            raise ValueError("Missing LM-head readout")
        return {**scorer.row, "cpu_reference_warn": bool(warn or prefix_warn)}

    with out.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generate(
            ids=ids,
            rows=rows,
            protocol=protocol,
            eos=eos,
            out=out,
            forward=forward,
            extend_from=args.extend_from / out.name
            if args.extend_from is not None
            else None,
        )
    print("REPORT", out, flush=True)


if __name__ == "__main__":
    main()
