"""Single-node GPQA prefill comparison at 2048 and 4096 tokens."""

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from urllib.request import urlopen

import activation_slices as slices
import screen_prefill

LENGTHS = (2048, 4096)
STAGES = re.compile(
    r"L(\d+)_(layer\.(?:input|output)|attn[01]\.(?:q_rope|q_absorbed|index_slots|attention|local_output)|moe\.(?:route_ids|combine|branch_with_identity))$"
)


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def checked(ids):
    if not isinstance(ids, list) or any(type(i) != int or i < 0 for i in ids):
        raise ValueError("expected an array of nonnegative integer token IDs")
    return ids


def publish(path, text):
    """Create a complete file once; retries may publish the identical contents."""
    with NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", delete=False
    ) as tmp:
        staged = Path(tmp.name)
    try:
        staged.write_text(text, encoding="utf-8")
        try:
            if os.name == "nt":
                staged.rename(path)  # Windows rename fails if the destination exists.
            else:
                os.link(staged, path)
        except FileExistsError:
            if path.read_text(encoding="utf-8") != text:
                raise ValueError(
                    f"conflicting result at {path}; use a new work directory"
                ) from None
    finally:
        staged.unlink(missing_ok=True)


def render_prompt(tokenizer, prompt):
    return checked(
        tokenizer.apply_chat_template(
            prompt,
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="max",
            return_dict=False,
        )
    )


def prediction_prefix(args):
    from transformers import AutoTokenizer

    cases = [r for r in slices.read(args.manifest) if r["case"] == args.case]
    if len(cases) != 1:
        raise ValueError(f"expected exactly one {args.case} case in manifest")
    case = cases[0]
    with args.predictions.open(encoding="utf-8") as stream:
        line = next(islice(stream, case["row"] - 1, case["row"]), "")
    if not line:
        raise ValueError("manifest row is outside predictions JSONL")
    record = json.loads(line)
    msgs = list(record["messages"])
    assistant = msgs.pop() if msgs and msgs[-1]["role"] == "assistant" else {}
    prompt = [{"role": m["role"], "content": m["content"]} for m in msgs]
    if digest(prompt) != case["prompt_sha256"] or prompt != case["messages"]:
        raise ValueError("prediction row and manifest have different prompts")
    choices = (record.get("model_output") or {}).get("choices") or []
    reply = choices[0]["message"] if choices else assistant
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, local_files_only=True, trust_remote_code=True
    )
    prompt_ids = render_prompt(tokenizer, prompt)
    # Use the earliest available assistant field; never silently splice parsed fields.
    field = "reasoning_content" if reply.get("reasoning_content") else "content"
    text = reply.get(field)
    if not isinstance(text, str) or not text:
        raise ValueError(f"prediction row has no usable assistant {field}")
    output_ids = checked(tokenizer.encode(text, add_special_tokens=False))
    return prompt_ids + output_ids, {
        "source": "reconstructed_prediction_text",
        "case": args.case,
        "prediction_row": case["row"],
        "prompt_sha256": case["prompt_sha256"],
        "field": field,
        "prompt_tokens": len(prompt_ids),
        "tokenizer": str(args.tokenizer),
    }


def prepare(args):
    if args.ids:
        data = slices.read(args.ids)
        if isinstance(data, dict):
            if "input_ids" in data and "prompt_ids" in data:
                raise ValueError(
                    "ambiguous ID fields; supply one prompt or a flat sequence"
                )
            ids = checked(
                data["input_ids"] if "input_ids" in data else data["prompt_ids"]
            )
            ids = ids + checked(data.get("output_ids", []))
        else:
            ids = checked(data)
        meta = {"source": "supplied_token_ids", "file": str(args.ids.resolve())}
    else:
        if not args.manifest or not args.tokenizer:
            raise ValueError(
                "--predictions requires --manifest and a local --tokenizer"
            )
        ids, meta = prediction_prefix(args)
    if len(ids) < max(LENGTHS):
        raise ValueError(f"only {len(ids)} tokens; need >=4096 from one sequence")
    ids = ids[: max(LENGTHS)]
    args.work.mkdir(parents=True, exist_ok=True)
    prefix = args.work / "prefix.json"
    payload = dict(prompt_ids=ids, sha256=digest(ids), **meta)
    publish(prefix, json.dumps(payload, ensure_ascii=False))
    print("PREPARED", prefix, meta, "sha256", payload["sha256"])


def fixed(work):
    rec = slices.read(work / "prefix.json")
    ids = checked(rec["prompt_ids"])
    if len(ids) != max(LENGTHS) or digest(ids) != rec["sha256"]:
        raise ValueError("prepared prefix changed or is incomplete")
    return ids


def run_path(work, label, n, ids):
    path = Path((work / f"{label}-{n}.path").read_text().strip())
    if not path.name.startswith(f"lcslice-{label}-"):
        raise ValueError(f"wrong capture label at {path}")
    actual = slices.read(path / "request.json")["input_ids"]
    if actual != ids[:n]:
        raise ValueError(f"{path}: expected exact {n}-token prefix")
    return path


def check_capacity(info):
    for key, need in (
        ("chunked_prefill_size", 4096),
        ("max_prefill_tokens", 4096),
        ("context_length", 4097),
        ("max_total_tokens", 4097),
        ("max_total_num_tokens", 4097),
        ("max_req_input_len", 4097),
    ):
        value = info.get(key)
        if isinstance(value, int) and 0 < value < need:
            raise ValueError(f"{key}={value}, need >= {need} for the long request")
    graph = (info.get("cuda_graph_config") or {}).get("prefill") or {}
    if graph.get("backend") not in (None, "disabled"):
        raise ValueError(
            "prefill graph enabled; use the existing eager capture launcher"
        )


def collect(args):
    ids = fixed(args.work)
    with urlopen(args.url.rstrip("/") + "/server_info", timeout=30) as resp:
        info = json.load(resp)
    check_capacity(info)
    for n in LENGTHS:
        mark = args.work / f"{args.label}-{n}.path"
        if mark.exists():
            old = run_path(args.work, args.label, n, ids)
            ranks = slices.manifests(old)
            if len(ranks) != args.tp or slices.read(old / "server.json").get(
                "model_path"
            ) != info.get("model_path"):
                raise ValueError(f"capture at {old} used a different TP or model")
            print("REUSE", old)
            continue
        path = slices.capture(
            SimpleNamespace(
                label=args.label,
                tp=args.tp,
                url=args.url,
                timeout=args.timeout,
                ids=args.work / "prefix.json",
                tokens=n,
            )
        )
        publish(mark, str(path.resolve()) + "\n")


def summarize(short, long):
    for key in sorted(short.keys() | long.keys()):
        node, tp = key
        a, b = short.get(key, {}), long.get(key, {})
        item = {"node": node, "tp": tp}
        if not a or not b or a.get("common_rows") != b.get("common_rows"):
            yield dict(**item, status="unpaired_window")
        elif "equal_id_sets" in a and "equal_id_sets" in b:
            yield dict(
                **item,
                status="ids",
                rows=a["common_rows"],
                changed_sets_2048=a["common_rows"] - a["equal_id_sets"],
                changed_sets_4096=b["common_rows"] - b["equal_id_sets"],
            )
        elif a.get("nonfinite") or b.get("nonfinite"):
            yield dict(
                **item,
                status="nonfinite",
                count_2048=a.get("nonfinite"),
                count_4096=b.get("nonfinite"),
            )
        elif (
            a.get("relative_l2") is not None
            and b.get("relative_l2") is not None
            and a.get("elements") == b.get("elements")
        ):
            yield dict(
                **item,
                status="numeric",
                rows=a["common_rows"],
                rel_2048=a["relative_l2"],
                rel_4096=b["relative_l2"],
                delta_pp=100 * (b["relative_l2"] - a["relative_l2"]),
                base_rms_2048=a["base_rms"],
                base_rms_4096=b["base_rms"],
                err_rms_2048=a["rms_error"],
                err_rms_4096=b["rms_error"],
            )
        else:
            yield dict(
                **item,
                status="unavailable",
                reason_2048=a.get("status", "undefined_relative_l2"),
                reason_4096=b.get("status", "undefined_relative_l2"),
            )


def compare(args):
    ids = fixed(args.work)
    runs = {
        (q, n): run_path(args.work, q, n, ids) for q in ("int8", "fp8") for n in LENGTHS
    }
    for label in ("int8", "fp8"):
        s, l = [slices.read(runs[label, n] / "server.json") for n in LENGTHS]
        for k in (
            "model_path",
            "quantization",
            "tp_size",
            "ep_size",
            "attn_dp_size",
            "moe_ascend_ops_config",
            "chunked_prefill_size",
            "kv_cache_dtype",
            "attention_backend",
            "enable_attn_tp_input_scattered",
            "dtype",
        ):
            if s.get(k) != l.get(k):
                raise ValueError(f"{label}: {k} changed between lengths")
        meta = [slices.read(runs[label, n] / "DONE_TP0.json") for n in LENGTHS]
        if any(meta[0][key] != meta[1][key] for key in ("layers", "topology")):
            raise ValueError(f"{label}: layer count or topology changed")
    screens = []
    for n in LENGTHS:
        a, b = runs["int8", n], runs["fp8", n]
        print(f"\nPREFIX {n} rows={n - 20}..{n - 1}", flush=True)
        screen_prefill.screen(
            SimpleNamespace(int8=a, fp8=b, atol=1e-5, rtol=0.1, peak_rtol=1.0, top=3)
        )
        with (b / "prefill_screen.jsonl").open() as stream:
            screens.append(
                {
                    (row["node"], row["tp"]): row
                    for row in map(json.loads, stream)
                    if STAGES.fullmatch(row["node"])
                }
            )
    result = list(summarize(*screens))
    target = args.work / "length_comparison.jsonl"
    with NamedTemporaryFile("w", dir=args.work, delete=False) as tmp:
        for row in result:
            tmp.write(json.dumps(row, allow_nan=False) + "\n")
    Path(tmp.name).replace(target)
    numerical = sorted(
        (r for r in result if r["status"] == "numeric"), key=lambda r: -r["delta_pp"]
    )

    def emit(r):
        print(
            f"{r['node']} TP{r['tp']} rows={r['rows']} relative_L2 "
            f"{r['rel_2048']:.2%} -> {r['rel_4096']:.2%} delta={r['delta_pp']:+.2f} pp "
            f"base_rms={r['base_rms_2048']:.5g}->{r['base_rms_4096']:.5g} "
            f"err_rms={r['err_rms_2048']:.5g}->{r['err_rms_4096']:.5g}"
        )

    print("\nLAYER_OUTPUT (largest signed delta per block)")
    for layer in range(meta[0]["layers"]):
        key = f"L{layer}_layer.output"
        row = next((r for r in numerical if r["node"] == key), None)
        if row:
            emit(row)
        else:
            print(key, "no paired finite relative L2")
    print("LARGEST_INCREASES (one TP per node)")
    shown = set()
    for r in numerical:
        if r["delta_pp"] <= 0 or len(shown) == 10:
            break
        if r["node"] not in shown:
            emit(r)
            shown.add(r["node"])
    for r in result:
        if r["status"] == "nonfinite":
            print("NONFINITE", r)
    print("COVERAGE", dict(Counter(r["status"] for r in result)))
    print("REPORT", target)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", required=True, type=Path)
    subs = cli.add_subparsers(dest="cmd", required=True)
    p = subs.add_parser("prepare")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ids", type=Path)
    mode.add_argument("--predictions", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--case", default="generic")
    p.add_argument("--tokenizer", type=Path)
    c = subs.add_parser("capture")
    c.add_argument("label", choices=("int8", "fp8"))
    c.add_argument("--tp", type=int, default=8)
    c.add_argument("--url", default="http://127.0.0.1:10086")
    c.add_argument("--timeout", type=int, default=3600)
    subs.add_parser("compare")
    args = cli.parse_args()
    if args.cmd == "prepare":
        prepare(args)
    elif args.cmd == "capture":
        if args.tp < 1 or any(n % args.tp for n in LENGTHS):
            cli.error("TP must be positive and divide both lengths")
        collect(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
