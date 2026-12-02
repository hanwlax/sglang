"""Score the repeat token across two matched, teacher-forced GPQA histories."""

import argparse
import json
import math
import uuid
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from gpqa_long_prefill import checked, digest, publish

PHASES = ("before", "first_word", "word_32")
TOP_K = 5


def request(url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=600) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(
            f"{url} HTTP {exc.code}: {exc.read(2048).decode(errors='replace')}"
        ) from exc


def load_histories(directory, manifest):
    histories = {}
    positions = []
    for name in ("generic", "control"):
        if not manifest.get(name):
            raise ValueError(f"positions.json missing {name} case")
        points = manifest[name]["points"]
        ids = checked(json.loads((directory / f"{name}_history.json").read_text()))
        marks = [points[phase]["target_position"] for phase in PHASES]
        if not 0 < marks[0] < marks[1] < marks[2] == len(ids) - 1:
            raise ValueError(f"invalid {name} positions for history length {len(ids)}")
        if positions and positions != marks:
            raise ValueError("control absolute positions differ from generic")
        positions = marks
        for phase, pos in zip(PHASES, marks):
            point = points[phase]
            if (
                point["input_position"],
                point["input_id"],
                point["target_id"],
                point["prefix_sha256"],
            ) != (pos - 1, ids[pos - 1], ids[pos], digest(ids[:pos])):
                raise ValueError(f"{name} {phase} history differs from positions.json")
        histories[name] = ids
    return histories, positions


def score_window(meta, ids, start, probe):
    if (
        meta.get("prompt_tokens") != len(ids)
        or (meta.get("finish_reason") or {}).get("type") == "abort"
    ):
        raise ValueError(
            f"unexpected prompt length or finish reason: {meta.get('prompt_tokens')}, {meta.get('finish_reason')}"
        )
    actual = meta["input_token_logprobs"]
    probes = meta["input_token_ids_logprobs"]
    tops = meta["input_top_logprobs"]
    if not len(actual) == len(probes) == len(tops) == len(ids) - start:
        raise ValueError("incomplete input logprob window")
    rows = []
    for i, (lp, tid, *_) in enumerate(actual):
        pos = start + i
        if tid != ids[pos]:
            raise ValueError(f"returned token at {pos} differs from history")
        if i == 0:  # SGLang's first input-logprob row is a placeholder.
            continue
        (probe_entry,) = probes[i]
        probe_lp, probe_id = probe_entry[:2]
        top = {token: value for value, token, *_ in tops[i]}
        if (
            probe_id != probe
            or len(top) != TOP_K
            or not all(math.isfinite(v) for v in (lp, probe_lp, *top.values()))
        ):
            raise ValueError(f"missing or invalid logprobs at {pos}")
        for token, value in ((probe, probe_lp), (tid, lp)):
            if token in top and abs(value - top[token]) > 1e-4:
                raise ValueError(f"top-{TOP_K} disagrees for token {token} at {pos}")
        if tid == probe and abs(lp - probe_lp) > 1e-4:
            raise ValueError(f"target and probed logprob differ at {pos}")
        competitor = max((t for t in top if t != probe), key=top.get)
        rows.append(
            {
                "position": pos,
                "target": tid,
                "target_logp": lp,
                "probe_logp": probe_lp,
                "probe_p": math.exp(probe_lp),
                "competitor": competitor,
                "gap": probe_lp - top[competitor],
                "top_ids": sorted(top, key=top.get, reverse=True),
            }
        )
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--positions", type=Path, required=True)
    cli.add_argument("--url", default="http://127.0.0.1:10086")
    cli.add_argument(
        "--baseline-only",
        action="store_true",
        help="Send only the generic history, with input logprobs disabled.",
    )
    args = cli.parse_args()
    manifest = json.loads(args.positions.read_text())
    histories, marks = load_histories(args.positions.parent, manifest)
    probe = histories["generic"][marks[1]]
    length = marks[-1] + 1
    url = args.url.rstrip("/")
    info = request(url + "/server_info")
    service = {
        key: info.get(key)
        for key in (
            "model_path",
            "tokenizer_path",
            "json_model_override_args",
            "tp_size",
            "dp_size",
            "ep_size",
            "context_length",
            "max_req_input_len",
            "max_total_num_tokens",
            "chunked_prefill_size",
        )
    }
    print(
        "SERVICE",
        json.dumps(service),
        f"input_tokens={length} probe={probe}",
        flush=True,
    )
    for key in ("max_req_input_len", "context_length", "max_total_num_tokens"):
        value = service[key]
        if isinstance(value, int) and (
            length >= value if key == "max_req_input_len" else length > value
        ):
            raise SystemExit(
                f"CAPACITY {key}={value} input_tokens={length}; no generate requests sent"
            )
    mode = "prefill_baseline" if args.baseline_only else "prefill_scores"
    out = args.positions.parent / (mode + "_" + uuid.uuid4().hex[:12])
    out.mkdir()
    for name in ("generic", "control"):
        ids = histories[name]
        rid = f"loop-score-{name}-{uuid.uuid4().hex[:12]}"
        start = marks[0] - 1
        payload = {
            "rid": rid,
            "cache_salt": rid,
            "input_ids": ids,
            "sampling_params": {"max_new_tokens": 0, "temperature": 1.0},
            "return_logprob": not args.baseline_only,
        }
        if not args.baseline_only:
            payload.update(
                logprob_start_len=start,
                token_ids_logprob=[probe],
                top_logprobs_num=TOP_K,
            )
        history_hash = digest(ids)
        print(
            "REQUEST",
            mode,
            name,
            f"rid={rid} tokens={len(ids)} sha256={history_hash}",
            flush=True,
        )
        meta = request(url + "/generate", payload)["meta_info"]
        if args.baseline_only:
            status = {
                key: meta.get(key)
                for key in ("id", "prompt_tokens", "cached_tokens", "finish_reason")
            }
            if (
                status["prompt_tokens"] != len(ids)
                or (status["finish_reason"] or {}).get("type") != "length"
            ):
                raise ValueError(
                    f"baseline did not complete the full prefill: {status}"
                )
            report = {
                "mode": mode,
                "rid": rid,
                "service": service,
                "history_sha256": history_hash,
                **status,
            }
            path = out / "generic.json"
            publish(path, json.dumps(report, indent=2) + "\n")
            print("BASELINE", json.dumps(status), flush=True)
            print("REPORT", path, flush=True)
            return
        rows = score_window(meta, ids, start, probe)
        repeat_rows = rows[marks[1] - marks[0] :]
        window = {
            "first_strict_top1_in_window": next(
                (row["position"] for row in rows if row["gap"] > 0), None
            ),
            "onset_through_word32_positions": len(repeat_rows),
            "onset_through_word32_probe_targets": sum(
                row["target"] == probe for row in repeat_rows
            ),
            "onset_through_word32_strict_top1": sum(
                row["gap"] > 0 for row in repeat_rows
            ),
        }
        report = {
            "window": window,
            "mode": "teacher_forced_prefill",
            "service": service,
            "url": url,
            "case": manifest[name],
            "history_sha256": history_hash,
            "rid": rid,
            "probe": probe,
            "rows": rows,
        }
        path = out / f"{name}.json"
        publish(path, json.dumps(report, indent=2) + "\n")
        for phase, pos in zip(PHASES, marks):
            print("SCORE", name, phase, json.dumps(rows[pos - marks[0]]))
        print("WINDOW", name, json.dumps(window))
        print("REPORT", path, flush=True)


if __name__ == "__main__":
    main()
