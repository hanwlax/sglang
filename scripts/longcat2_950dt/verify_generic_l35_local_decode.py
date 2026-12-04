"""Run paired 38-layer GPQA #71 greedy continuations on one host, without a server."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import monotonic

from verify_generic_o_proj_38l import save
from verify_generic_prefix_parallel import distribute, experiment_logs, launch_stage

ARMS = ("archived_fp8", "published_up")
WORKER = Path(__file__).with_name("generic_l35_stream_worker.py")


def pair_results(start, arms, limit, replay_sha):
    steps = {}
    summaries = {}
    common = None
    for arm in ARMS:
        result = arms[arm]
        protocol = result["protocol"]
        if (
            protocol["arm"],
            protocol["start"],
            protocol["max_new_tokens"],
            protocol["replay_sha256"],
        ) != (arm, start, limit, replay_sha):
            raise ValueError(f"Unexpected {arm} run identity at {start}")
        matched = {k: v for k, v in protocol.items() if k not in ("arm", "model")}
        if common is not None and matched != common:
            raise ValueError("The two arms used different greedy protocols")
        common = matched
        rows, ids, finish = result["steps"], result["output_ids"], result["finish"]
        if (
            not 1 <= len(ids) <= limit
            or ids != [s["token_id"] for s in rows]
            or any(s["target_position"] != start + i for i, s in enumerate(rows))
            or rows[0]["prefix_sha256"] != protocol["prefix_sha256"]
            or finish not in ("length", "eos")
            or (finish == "length" and len(ids) != limit)
        ):
            raise ValueError(
                f"Incomplete or inconsistent {arm} continuation at {start}"
            )
        steps[arm] = rows
        summaries[arm] = {
            "output_ids": ids,
            "finish": finish,
            "first_gap": rows[0]["gap"],
            "first_rank": rows[0]["rank"],
            "first_archive_comparison": rows[0]["archive"],
            "longest_generic_run": result["longest_generic_run"],
            "given_trailing_generics": result["given_trailing_generics"],
            "initial_new_generics": result["initial_new_generics"],
            "ends_in_generic_at_budget": result["ends_in_generic_at_budget"],
        }

    divergence = None
    for left, right in zip(steps[ARMS[0]], steps[ARMS[1]]):
        if left["prefix_sha256"] != right["prefix_sha256"]:
            raise ValueError("Compared arms have different inputs before divergence")
        if left["token_id"] != right["token_id"]:
            divergence = left["target_position"]
            break
    return {"first_divergence_position": divergence, **summaries}


def run(args):
    started = monotonic()
    report = args.replay_report.resolve(strict=True)
    replay_sha = hashlib.sha256(report.read_bytes()).hexdigest()
    out = (
        args.run_dir or report.parent / f"local_greedy_{args.max_new_tokens}"
    ).resolve()
    out.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-u",
        str(WORKER),
        "--replay-report",
        str(report),
        "--run-dir",
        str(out),
        "--max-new-tokens",
        str(args.max_new_tokens),
    ]
    jobs = [(pos, arm) for pos in args.starts for arm in ARMS]
    with experiment_logs(out) as (logs, lock):
        print(
            "RUN", out, "DEVICES", args.devices[: len(jobs)], "LOGS", logs, flush=True
        )

        def launch(device, job):
            pos, arm = job
            launch_stage(
                command,
                f"{arm}_{pos}",
                device,
                ["--start", str(pos), "--arm", arm],
                logs,
                lock,
            )

        distribute(args.devices, jobs, launch)
        if hashlib.sha256(report.read_bytes()).hexdigest() != replay_sha:
            raise ValueError("Replay report changed during the local run")
        pairs = {}
        for pos in args.starts:
            arms = {a: json.loads((out / f"{a}_{pos}.json").read_bytes()) for a in ARMS}
            pair = pairs[str(pos)] = pair_results(
                pos, arms, args.max_new_tokens, replay_sha
            )
            print("LOCAL_GREEDY", pos, json.dumps(pair), flush=True)
        elapsed = round(monotonic() - started, 1)
        name = (
            "local_greedy_"
            + "_".join(str(p) for p in sorted(args.starts))
            + "_comparison.json"
        )
        save(
            out,
            name,
            {
                "method": "greedy_argmax_on_cropped_prefix_layer_stream",
                "replay_report": str(report),
                "replay_sha256": replay_sha,
                "max_new_tokens": args.max_new_tokens,
                "pairs": pairs,
                "elapsed_s_this_invocation": elapsed,
            },
        )
        print("REPORT", out / name, "elapsed_s", elapsed, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--replay-report",
        type=Path,
        required=True,
        help="l35_published_replay_*/comparison.json",
    )
    cli.add_argument(
        "--devices",
        nargs="+",
        type=int,
        default=[0, 1],
        help="Available logical device IDs on this host",
    )
    cli.add_argument(
        "--starts", nargs="+", type=int, choices=[9506, 9507], default=[9507]
    )
    cli.add_argument(
        "--max-new-tokens",
        type=int,
        default=2,
        help="Each step scores the actual growing prefix",
    )
    cli.add_argument(
        "--run-dir", type=Path, help="Reuse the same output directory to resume"
    )
    args = cli.parse_args()
    if args.max_new_tokens < 1 or min(args.devices) < 0:
        cli.error("Supply a positive token budget and nonnegative devices")
    if len(set(args.starts)) != len(args.starts) or len(set(args.devices)) != len(
        args.devices
    ):
        cli.error("Supply distinct starts and distinct devices")
    run(args)


if __name__ == "__main__":
    main()
