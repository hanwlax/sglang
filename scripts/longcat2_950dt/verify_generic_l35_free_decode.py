"""Paired free continuations from the archived GPQA #71 prefixes on full FP8 servers."""

import argparse
import fcntl
import hashlib
import json
import math
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from verify_generic_o_proj_38l import HISTORY_SHA, PROBE, digest, load_history, save

ARMS = ("archived_fp8", "published_up")
STARTS = (9506, 9507)  # target positions; the request ends one token earlier
CONFIG_FIELDS = (
    "version",
    "tp_size",
    "pp_size",
    "dp_size",
    "attn_dp_size",
    "moe_a2a_backend",
    "moe_runner_backend",
    "disable_custom_all_reduce",
    "ep_size",
    "nnodes",
    "attention_backend",
    "prefill_attention_backend",
    "decode_attention_backend",
    "sampling_backend",
    "enable_deterministic_inference",
    "disable_cuda_graph",
    "speculative_algorithm",
    "speculative_draft_model_path",
    "speculative_num_steps",
    "speculative_eagle_topk",
    "speculative_num_draft_tokens",
    "chunked_prefill_size",
    "disable_radix_cache",
    "enable_dp_attention",
    "dtype",
    "quantization",
    "context_length",
    "json_model_override_args",
    "model_impl",
    "skip_tokenizer_init",
    "sampling_default_params",
)


def request(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=900) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} from {url}: {exc.read(2048)!r}") from exc


def service_info(url, model, sampling, n_tokens):
    cfg = json.loads((model / "config.json").read_text())
    info = request(url + "/server_info")
    loaded = request(url + "/model_info")
    if not loaded.get("model_path") or Path(loaded["model_path"]).resolve() != model:
        raise ValueError(f"{url} serves {loaded.get('model_path')!r}; expected {model}")
    overrides = info.get("json_model_override_args") or {}
    if isinstance(overrides, str):
        overrides = json.loads(overrides)
    effective = {**cfg, **overrides}
    if int(effective.get("num_hidden_layers") or effective["num_layers"]) != 38:
        raise ValueError(f"{url} is not configured for the complete 38-layer model")
    if (
        loaded.get("is_generation") is False
        or info.get("load_format") == "dummy"
        or loaded.get("load_format") == "dummy"
    ):
        raise ValueError(f"{url} is not a loaded generation checkpoint")
    if sampling and info.get("enable_deterministic_inference") is not True:
        raise ValueError(
            "This server has not enabled the per-request sampling_seed path; run greedy only or use matched seed-capable servers"
        )
    if any(
        type(info.get(k)) is not int for k in ("tp_size", "pp_size", "ep_size")
    ) or not any(type(info.get(k)) is int for k in ("dp_size", "attn_dp_size")):
        raise ValueError("Server did not identify its parallelism configuration")
    if info.get("context_length") and n_tokens > info["context_length"]:
        raise ValueError(f"{n_tokens} requested tokens exceed context_length")
    config = {k: info.get(k) for k in CONFIG_FIELDS}
    if (
        config["speculative_draft_model_path"]
        and Path(config["speculative_draft_model_path"]).resolve() == model
    ):
        config["speculative_draft_model_path"] = "<current model>"
    return {
        "model_path": str(model),
        "config": config,
        "weight_version": loaded.get("weight_version"),
        "startup_time": info.get("startup_time"),
    }


def run_stats(prefix, output, finish):
    start = len(prefix)
    prior = next(
        (i for i, token in enumerate(reversed(prefix)) if token != PROBE), len(prefix)
    )
    leading = 0
    while leading < len(output) and output[leading] == PROBE:
        leading += 1
    longest = prior
    first32 = None
    run = prior
    for i, tok in enumerate(output):
        run = run + 1 if tok == PROBE else 0
        longest = max(longest, run)
        if run == 32 and first32 is None:
            first32 = start + i - 31
    return {
        "first_output_id": output[0],
        "given_trailing_generics": prior,
        "initial_new_generics": leading,
        "longest_generic_run": longest,
        "first_run32_start_position": first32,
        "first_non_generic_position": start + leading
        if leading < len(output)
        else None,
        "ends_in_generic_at_budget": finish == "length" and output[-1] == PROBE,
    }


def capture(url, model, ids, protocol, arm, out, before):
    sampling = protocol["sampling"]
    limit = protocol["max_new_tokens"]
    cases = [("greedy", None, {"temperature": 0.0})]
    if sampling is not None:
        cases.extend(
            ("sample", seed, {**sampling, "sampling_seed": seed})
            for seed in protocol["seeds"]
        )
    results = []
    trial_count = len(STARTS) * len(cases)
    start_arm = monotonic()
    for pos in STARTS:
        prefix = ids[:pos]
        for mode, seed, params in cases:
            rid = "generic71-" + uuid.uuid4().hex
            payload = {
                "rid": rid,
                "cache_salt": rid,
                "input_ids": prefix,
                "return_prompt_token_ids": True,
                "sampling_params": {
                    **params,
                    "max_new_tokens": limit,
                    "no_stop_trim": True,
                },
                "stream": False,
            }
            start = monotonic()
            response = request(url + "/generate", payload)
            meta = response["meta_info"]
            output = response["output_ids"]
            finish = meta["finish_reason"]["type"]
            if (
                meta["id"] != rid
                or meta["prompt_tokens"] != pos
                or response.get("prompt_token_ids") != prefix
                or not isinstance(output, list)
                or not 0 < len(output) <= limit
                or any(type(t) is not int or t < 0 for t in output)
                or meta["completion_tokens"] != len(output)
                or finish not in ("stop", "length")
                or (finish == "length" and len(output) != limit)
            ):
                raise ValueError(
                    f"{rid}: unexpected prompt, output token IDs, length or finish reason"
                )
            stats = run_stats(prefix, output, finish)
            row = {
                "target_position": pos,
                "mode": mode,
                "seed": seed,
                "rid": rid,
                "output_ids": output,
                "finish": meta["finish_reason"],
                "prompt_ids_verified": True,
                "cached_tokens": meta.get("cached_tokens"),
                "elapsed_s": round(monotonic() - start, 3),
                **stats,
            }
            results.append(row)
            estimated_remaining = (
                (monotonic() - start_arm) / len(results) * (trial_count - len(results))
            )
            print(
                "FREE",
                arm,
                pos,
                mode,
                seed,
                json.dumps(stats),
                "remaining_estimate_s",
                round(estimated_remaining, 1),
                flush=True,
            )
    if before != service_info(url, model, sampling is not None, max(STARTS) + limit):
        raise ValueError(f"{url} server identity/configuration changed during capture")
    save(
        out,
        arm + ".json",
        {
            "arm": arm,
            "url": url,
            "protocol": protocol,
            "service": before,
            "cases": results,
        },
    )


def compare(arms):
    left, right = (arms[a] for a in ARMS)
    if (
        left["protocol"] != right["protocol"]
        or left["service"]["config"] != right["service"]["config"]
    ):
        raise ValueError(
            "The paired runs used different prefixes, sampling settings or server configurations"
        )
    pairs = []
    summary = {}
    for a, b in zip(left["cases"], right["cases"], strict=True):
        key = ("target_position", "mode", "seed")
        if any(a[k] != b[k] for k in key):
            raise ValueError("Paired generation arms have different case IDs")
        n = min(len(a["output_ids"]), len(b["output_ids"]))
        i = next((i for i in range(n) if a["output_ids"][i] != b["output_ids"][i]), n)
        unequal = a["output_ids"] != b["output_ids"]
        pairs.append(
            {
                **{k: a[k] for k in key},
                "common_new_tokens": i,
                "first_divergence_position": a["target_position"] + i
                if unequal
                else None,
                **{
                    arm: {
                        k: r[k]
                        for k in (
                            "first_output_id",
                            "initial_new_generics",
                            "longest_generic_run",
                            "first_run32_start_position",
                            "ends_in_generic_at_budget",
                        )
                    }
                    for arm, r in zip(ARMS, (a, b))
                },
            }
        )
        key = f"{a['target_position']}_{a['mode']}"
        tally = summary.setdefault(
            key,
            {
                "paired_trials": 0,
                "run32": dict.fromkeys(ARMS, 0),
                "first_new_is_generic": dict.fromkeys(ARMS, 0),
            },
        )
        tally["paired_trials"] += 1
        for arm, row in zip(ARMS, (a, b)):
            tally["run32"][arm] += row["first_run32_start_position"] is not None
            tally["first_new_is_generic"][arm] += row["first_output_id"] == PROBE
    return {
        "protocol": left["protocol"],
        "services": {a: arms[a]["service"] for a in ARMS},
        "pairs": pairs,
        "summary": summary,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--view",
        type=Path,
        required=True,
        help="The serving_published_up directory prepared for the replay",
    )
    cli.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="New output directory, or same directory for the second arm",
    )
    cli.add_argument("--archived-url")
    cli.add_argument("--published-url")
    cli.add_argument(
        "--sampling-json",
        type=Path,
        help="Explicit stochastic sampling parameters (in addition to greedy)",
    )
    cli.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help="Paired per-request seeds for the sampled cases",
    )
    cli.add_argument("--max-new-tokens", type=int, default=64)
    args = cli.parse_args()
    urls = {
        k: v.rstrip("/")
        for k, v in zip(ARMS, (args.archived_url, args.published_url))
        if v
    }
    if not urls or len(set(urls.values())) != len(urls):
        cli.error(
            "Specify one endpoint per invocation or two distinct concurrent endpoints"
        )
    seeds = args.seeds or []
    if (
        bool(args.sampling_json) != bool(seeds)
        or len(set(seeds)) != len(seeds)
        or any(not -(2**63) <= s < 2**63 for s in seeds)
    ):
        cli.error("Provide --sampling-json and distinct signed 64-bit --seeds together")
    if args.max_new_tokens < 32:
        cli.error("--max-new-tokens must be at least 32 to measure the repeat window")
    sampling = json.loads(args.sampling_json.read_text()) if seeds else None
    if seeds:
        allowed = {
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "frequency_penalty",
            "presence_penalty",
            "repetition_penalty",
            "min_new_tokens",
            "stop",
            "stop_token_ids",
            "stop_regex",
            "ignore_eos",
            "logit_bias",
        }
        if (
            not isinstance(sampling, dict)
            or set(sampling) - allowed
            or not math.isfinite(sampling.get("temperature", 0))
            or sampling.get("temperature", 0) <= 0
        ):
            cli.error(
                "Sampling JSON requires a positive finite temperature and supported generation parameters"
            )
    view = args.view.resolve(strict=True)
    manifest_file = view / "l35_serving_view.json"
    manifest = json.loads(manifest_file.read_text())
    path = Path(manifest["replay_report"])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["replay_sha256"]:
        raise ValueError("Serving view and published-up replay digest disagree")
    meta = json.loads(data)["meta"]
    models = {
        a: Path(manifest[k]).resolve(strict=True)
        for a, k in zip(ARMS, ("archived_model", "published_model"))
    }
    if (
        models["published_up"] != view
        or models["archived_fp8"] != Path(meta["archived_model"]).resolve()
        or models["archived_fp8"] == view
        or meta["weight_sha256"] != manifest["weight_sha256"]
    ):
        raise ValueError(
            "Model paths or operand hashes differ from the verified replay"
        )
    ids, _ = load_history(Path(meta["positions"]))
    protocol = {
        "history_sha256": HISTORY_SHA,
        "history_source": "archived re-encoded GPQA #71",
        "prefix_sha256": {str(p): digest(ids[:p]) for p in STARTS},
        "replay_sha256": manifest["replay_sha256"],
        "view_sha256": hashlib.sha256(manifest_file.read_bytes()).hexdigest(),
        "sampling": sampling,
        "seeds": seeds,
        "max_new_tokens": args.max_new_tokens,
        "generic_id": PROBE,
    }
    out = args.run_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".capture.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        services = {}
        for arm in ARMS:
            path = out / (arm + ".json")
            if path.exists():
                previous = json.loads(path.read_text())
                if arm in urls or previous["protocol"] != protocol:
                    raise ValueError(
                        f"Output exists or settings differ: {path}. Use a fresh --run-dir for a new pair."
                    )
                services[arm] = previous["service"]
            elif arm in urls:
                services[arm] = service_info(
                    urls[arm],
                    models[arm],
                    sampling is not None,
                    max(STARTS) + args.max_new_tokens,
                )
        if len(services) == 2:
            left, right = (services[a]["config"] for a in ARMS)
            changed = [k for k in CONFIG_FIELDS if left[k] != right[k]]
            if changed:
                raise ValueError(
                    f"Paired server settings differ before generation: {changed}"
                )
        with ThreadPoolExecutor(max_workers=len(urls)) as pool:
            tasks = [
                pool.submit(capture, url, models[a], ids, protocol, a, out, services[a])
                for a, url in urls.items()
            ]
            for task in tasks:
                task.result()
        if all((out / (a + ".json")).exists() for a in ARMS):
            result = compare(
                {a: json.loads((out / (a + ".json")).read_text()) for a in ARMS}
            )
            save(out, "comparison.json", result)
            print(
                "FREE_SUMMARY",
                json.dumps(result["summary"]),
                "REPORT",
                out / "comparison.json",
                flush=True,
            )
        else:
            print("SAVED", out / (next(iter(urls)) + ".json"), flush=True)


if __name__ == "__main__":
    main()
