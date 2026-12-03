#!/usr/bin/env python3
"""Send a deterministic long prompt (from GPQA pre-collapse prefix) to a running SGLang server.

Saves returned token IDs and top-logprobs to JSON so Eager vs ACLGraph runs
can be compared directly, while triggering ``SGLANG_LONGCAT_CPU_VERIFY_DIR``
captures on the server side.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checkpoint_paths import checkpoint_path  # noqa: E402
from verify_38layer_stream import extract_prompt_tokens  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:10086/generate")
    parser.add_argument("--model-path", type=checkpoint_path, default=None)
    parser.add_argument("--pred-jsonl", type=Path, default=None)
    parser.add_argument("--case-word", default="generic")
    parser.add_argument("--case-index", type=int, default=None)
    parser.add_argument("--max-prompt-tokens", type=int, default=8192)
    parser.add_argument("--backoff-words", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=6)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--compare", nargs=2, type=Path, default=None, help="Compare two saved response JSON files")
    args = parser.parse_args()

    if args.compare:
        a = json.loads(args.compare[0].read_text())
        b = json.loads(args.compare[1].read_text())
        ids_a = a.get("output_ids", [])
        ids_b = b.get("output_ids", [])
        n = min(len(ids_a), len(ids_b))
        first_diff = next((i for i in range(n) if ids_a[i] != ids_b[i]), None)
        if first_diff is None and len(ids_a) != len(ids_b):
            first_diff = n
        matched = n if first_diff is None else first_diff
        lp_a = a.get("meta_info", {}).get("output_token_logprobs", [])
        lp_b = b.get("meta_info", {}).get("output_token_logprobs", [])
        diffs = [abs(x[0] - y[0]) for x, y in zip(lp_a[:matched], lp_b[:matched])]
        print(f"A ({args.compare[0].name}): len={len(ids_a)} spec_verify_ct={a.get('meta_info', {}).get('spec_verify_ct')} ids={ids_a[:16]}...")
        print(f"B ({args.compare[1].name}): len={len(ids_b)} spec_verify_ct={b.get('meta_info', {}).get('spec_verify_ct')} ids={ids_b[:16]}...")
        print(
            f"exact_ids_match={ids_a == ids_b} matched_prefix={matched}/{max(len(ids_a), len(ids_b))} "
            f"first_diff_idx={first_diff} max_prefix_logprob_diff={max(diffs) if diffs else 0.0:.6f}"
        )
        if first_diff is not None and first_diff < n:
            print(
                f"  at idx {first_diff}: A_id={ids_a[first_diff]} lp={lp_a[first_diff] if first_diff < len(lp_a) else None} | "
                f"B_id={ids_b[first_diff]} lp={lp_b[first_diff] if first_diff < len(lp_b) else None}"
            )
        return 0 if ids_a == ids_b else 1

    if args.model_path is None:
        parser.error("--model-path is required unless --compare is specified")

    ids, desc = extract_prompt_tokens(
        args.model_path,
        args.pred_jsonl,
        args.case_word,
        args.case_index,
        args.max_prompt_tokens,
        args.backoff_words,
    )
    print(f"[CLIENT] Sending {desc} ({ids.numel()} prompt tokens) -> {args.url}")
    payload = {
        "input_ids": ids.tolist(),
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": args.max_new_tokens,
        },
        "return_logprob": True,
        "top_logprobs_num": 5,
    }
    req = urllib.request.Request(
        args.url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    print(
        f"[CLIENT] Done: output_ids={res.get('output_ids')} "
        f"finish_reason={res.get('meta_info', {}).get('finish_reason')}"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"[CLIENT] Saved response to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
