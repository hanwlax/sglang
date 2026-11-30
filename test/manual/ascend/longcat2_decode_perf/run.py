"""Warm each DP's shared prefix, then measure 32 native streaming requests."""

import argparse
import asyncio
import hashlib
import json
import statistics
import time
import uuid
from pathlib import Path

import aiohttp


def validate_server_config(info, ep_size):
    if not isinstance(info, dict):
        raise ValueError("Expected an object from /get_server_info")
    # Python's endpoint exposes resolved fields at the top level. Some older
    # adapters wrap the same fields in server_args.
    config = info if "tp_size" in info else info.get("server_args")
    if not isinstance(config, dict):
        raise ValueError(f"No server configuration found; response keys={sorted(info)}")
    expected = {"tp_size": 8, "attn_dp_size": 8, "ep_size": ep_size,
                "max_running_requests": 32}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Server {key}={config.get(key)}, require {value}")
    if config.get("speculative_algorithm") or config.get("disable_radix_cache"):
        raise ValueError("This single-token-step benchmark requires NEXTN off and radix on")
    if ep_size == 1 and config.get("moe_a2a_backend") not in (None, "none"):
        raise ValueError("EP1 run requires --moe-a2a-backend none")
    return config


async def request(session, url, body, record, on_progress=None):
    begin = time.perf_counter()
    first = last = None
    first_count = last_count = 0
    done = False
    meta = {}
    async with session.post(url + "/generate", json=body) as response:
        response.raise_for_status()
        with record.open("wb") as raw:
            async for line in response.content:
                raw.write(line)
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(event["error"])
                meta = event.get("meta_info") or {}
                count = meta.get("completion_tokens", 0)
                if count > last_count:
                    last = time.perf_counter()
                    if first is None:
                        first, first_count = last, count
                    last_count = count
                    if on_progress is not None:
                        on_progress(body["rid"], count)
    if not done or first is None or (meta.get("finish_reason") or {}).get("type") != "length":
        raise RuntimeError(f"Incomplete response {body['rid']}: {meta}")
    if last_count != body["sampling_params"]["max_new_tokens"]:
        raise RuntimeError(f"Output length mismatch: {last_count}")
    steps = last_count - first_count
    result = {"rid": body["rid"], "dp": body["routed_dp_rank"],
              "input_tokens": len(body["input_ids"]), "output_tokens": last_count,
              "cached_tokens": meta.get("cached_tokens"),
              "ttft_ms": (first - begin) * 1000, "first_event_tokens": first_count,
              "tpot_ms": (last - first) * 1000 / steps if steps else None,
              "meta_info": meta}
    return result


class ProfileTrigger:
    """Arm one server-side capture after every measured request is decoding."""

    def __init__(self, request_ids, threshold):
        self.progress = dict.fromkeys(request_ids, 0)
        self.threshold = threshold
        self.ready = asyncio.Event()

    def update(self, rid, count):
        self.progress[rid] = max(self.progress[rid], count)
        if min(self.progress.values()) >= self.threshold:
            self.ready.set()

    async def capture(self, session, url, folder, steps, record):
        await self.ready.wait()
        if max(self.progress.values()) + steps >= 1024:
            raise RuntimeError("Profile window missed: some requests are too close to completion")
        payload = {"output_dir": str(folder), "num_steps": steps,
                   "activities": ["CPU", "GPU"], "with_stack": False,
                   "record_shapes": True, "detailed_annotations": True}
        evidence = {"request": payload, "completion_tokens_at_trigger": dict(self.progress)}
        record.write_text(json.dumps(evidence, indent=2))
        async with session.post(url + "/start_profile", json=payload) as response:
            evidence["status"] = response.status
            evidence["response"] = await response.text()
            record.write_text(json.dumps(evidence, indent=2))
            response.raise_for_status()
        print(f"PROFILE_STARTED: {folder}; automatic stop after {steps} forward steps", flush=True)


async def main(args):
    manifest = json.loads((args.data / "manifest.json").read_text())
    rows = [json.loads(line) for line in (args.data / "requests.jsonl").read_text().splitlines()]
    prefix = json.loads((args.data / "prefix.json").read_text())
    digest = hashlib.sha256(json.dumps(prefix, separators=(",", ":")).encode()).hexdigest()
    if len(prefix) != 65536 or digest != manifest["prefix_sha256"]:
        raise ValueError("Prefix length or hash mismatch")
    if len(rows) != 32 or any(r["input_ids"] != prefix for r in rows):
        raise ValueError("Require 32 identical exact-token prompts")
    for rank in range(8):
        if sum(r["routed_dp_rank"] == rank for r in rows) != 4:
            raise ValueError("Expected exactly four requests per DP")
    args.out.mkdir(parents=True, exist_ok=False)
    run_id = uuid.uuid4().hex[:10]
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as session:
        for endpoint in ("get_server_info", "get_model_info"):
            async with session.get(args.url + "/" + endpoint) as resp:
                resp.raise_for_status()
                text = await resp.text()
                (args.out / (endpoint + ".json")).write_text(text)
                if endpoint == "get_server_info":
                    validate_server_config(json.loads(text), args.ep_size)

        async def send(body, tag, on_progress=None):
            return await request(session, args.url, body, args.out / (tag + ".sse"), on_progress)

        warm = []
        for rank in range(8):
            body = {"rid": f"d64k-{run_id}-warm-dp{rank}", "input_ids": prefix,
                    "routed_dp_rank": rank, "stream": True,
                    "sampling_params": {"temperature": 0.0, "max_new_tokens": 2,
                                        "ignore_eos": True}}
            warm.append(send(body, f"warm-dp{rank}"))
        results = await asyncio.gather(*warm)
        (args.out / "warmup.json").write_text(json.dumps(results, indent=2))

        # Check every DP can actually read its own warmed prefix before timing.
        probes = []
        for rank in range(8):
            body = {"rid": f"d64k-{run_id}-probe-dp{rank}", "input_ids": prefix,
                    "routed_dp_rank": rank, "stream": True,
                    "sampling_params": {"temperature": 0.0, "max_new_tokens": 2,
                                        "ignore_eos": True}}
            probes.append(send(body, f"probe-dp{rank}"))
        results = await asyncio.gather(*probes)
        minimum = len(prefix) - args.page_size
        (args.out / "probes.json").write_text(json.dumps(results, indent=2))
        if any((r["cached_tokens"] or 0) < minimum for r in results):
            raise RuntimeError(f"Warm cache probe below {minimum}, see probes.json")
        print(f"All 8 DP prefix probes passed, cached_tokens >= {minimum}", flush=True)

        for i, row in enumerate(rows):
            row["rid"] = f"d64k-{run_id}-req{i}"
        profile_dir = getattr(args, "profile_dir", None)
        trigger = profile_task = None
        if profile_dir is not None:
            trigger = ProfileTrigger([row["rid"] for row in rows], args.profile_after_tokens)
            profile_task = asyncio.create_task(trigger.capture(
                session, args.url, profile_dir, args.profile_steps, args.out / "profile_request.json"))
        futures = [send(row, f"request-{i:02}", trigger.update if trigger else None)
                   for i, row in enumerate(rows)]
        results = await asyncio.gather(*futures, return_exceptions=True)
        valid = []
        errors = []
        if profile_task is not None:
            if not trigger.ready.is_set():
                profile_task.cancel()
                await asyncio.gather(profile_task, return_exceptions=True)
                errors.append("Profile not triggered: not all 32 requests reached the token threshold")
            else:
                try:
                    await profile_task
                except Exception as exc:
                    errors.append(f"Profile start failed: {exc!r}")
        with (args.out / "results.jsonl").open("w") as out:
            for result in results:
                if isinstance(result, BaseException):
                    errors.append(repr(result))
                    continue
                valid.append(result)
                out.write(json.dumps(result) + "\n")
                print(json.dumps({k: result[k] for k in ("rid", "dp", "cached_tokens", "tpot_ms")}))
        complete = len(valid) == 32 and not errors
        cache_ok = complete and all((r["cached_tokens"] or 0) >= minimum for r in valid)
        values = [r["tpot_ms"] for r in valid if r["tpot_ms"] is not None]
        summary = {"requests": len(valid), "errors": errors,
                   "profile_enabled": profile_dir is not None,
                   "latency_run_kind": "profile_overhead_included" if profile_dir else "baseline",
                   "original_model_performance_equivalence_verified": False,
                   "prefix_sha256": digest, "cache_verified": cache_ok,
                   "tpot_mean_ms": statistics.mean(values) if values else None,
                   "tpot_max_request_ms": max(values) if values else None,
                   "mean_below_6ms": cache_ok and bool(values) and statistics.mean(values) < 6.0,
                   "all_requests_below_6ms": cache_ok and len(values) == 32 and max(values) < 6.0,
                   "metric": "(last token event - first token event) / token count difference"}
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        if not complete or not cache_ok:
            raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:10086")
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--page-size", type=int, default=128)
    parser.add_argument("--ep-size", type=int, choices=[1, 2, 4, 8], default=1)
    parser.add_argument("--profile-dir", type=Path, help="New absolute directory on the server host")
    parser.add_argument("--profile-after-tokens", type=int, default=128)
    parser.add_argument("--profile-steps", type=int, default=4)
    args = parser.parse_args()
    if args.profile_dir is not None:
        if not args.profile_dir.is_absolute() or args.profile_dir.exists():
            parser.error("--profile-dir must be a new absolute server-host directory")
        if (not 1 <= args.profile_after_tokens < 1024 or not 1 <= args.profile_steps <= 16
                or args.profile_after_tokens + args.profile_steps >= 1024):
            parser.error("Profile threshold must leave room for 1..16 capture steps before token 1024")
    asyncio.run(main(args))
