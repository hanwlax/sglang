"""Prepare offline, token-aligned GPQA loop and control histories."""

import argparse
import json
import re
from itertools import islice
from pathlib import Path

from gpqa_long_prefill import checked, digest, fixed, publish, render_prompt

MIN_RUN = 32
FINAL = re.compile(r"(?im)^\s*ANSWER:\s*\(?([A-D])\)?[.\s]*\Z")


def messages(record):
    msgs = list(record["messages"])
    last = msgs.pop() if msgs and msgs[-1]["role"] == "assistant" else {}
    choices = (record.get("model_output") or {}).get("choices") or [{}]
    choice = choices[0]
    prompt = [{"role": m["role"], "content": m["content"]} for m in msgs]
    return prompt, choice.get("message") or last, choice.get("finish_reason")


def first_run(text, word=None):
    # Whitespace-delimited words, consistent with the GPQA replay detector.
    previous = None
    count = 0
    for token in re.finditer(r"\S+", text):
        current = token.group().casefold()
        if current != previous:
            start, count, previous = token.start(), 0, current
        count += 1
        if count == MIN_RUN and (word is None or current == word):
            return start, token.start()
    return None


def prepare(args, tokenizer):
    manifest = json.loads(args.manifest.read_text())
    (case,) = (item for item in manifest if item["case"] == "generic")
    excluded = {item["prompt_sha256"] for item in manifest}
    with args.predictions.open() as stream:
        line = next(islice(stream, case["row"] - 1, case["row"]), "")
    prompt, reply, finish = messages(json.loads(line))
    if prompt != case["messages"] or digest(prompt) != case["prompt_sha256"]:
        raise ValueError("manifest and prediction prompt differ")
    field = "reasoning_content" if reply.get("reasoning_content") else "content"
    text = reply[field]
    starts = first_run(text, "generic")
    if starts is None:
        raise ValueError(f"no run of {MIN_RUN} consecutive generic words in {field}")
    enc = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True, truncation=False
    )
    prompt_ids = render_prompt(tokenizer, prompt)
    ids = prompt_ids + checked(enc["input_ids"])
    known = fixed(args.work)
    if ids[: len(known)] != known:
        raise ValueError(
            "reconstructed generic history differs from the verified 4096-token prefix"
        )
    offsets = enc["offset_mapping"]

    def target_index(char):
        for i, (a, b) in enumerate(offsets):
            if a <= char < b:
                return len(prompt_ids) + i
        raise ValueError(f"tokenizer offsets do not cover character {char}")

    onset, stable = map(target_index, starts)
    targets = {"before": onset - 64, "first_word": onset, "word_32": stable}
    if targets["before"] <= len(prompt_ids) or stable <= onset:
        raise ValueError("insufficient distinct generated history for three windows")

    def save_case(label, row, prompt, prompt_len, history, reason):
        marks = {}
        for phase, idx in targets.items():
            prefix = history[:idx]
            marks[phase] = {
                "input_position": idx - 1,
                "input_id": prefix[-1],
                "target_position": idx,
                "output_index": idx - prompt_len,
                "target_id": history[idx],
                "prefix_sha256": digest(prefix),
            }
        # One history per case; slice [:target_position] to predict the next token.
        publish(
            args.out / (label + "_history.json"),
            json.dumps(history[: stable + 1], separators=(",", ":")),
        )
        return {
            "prediction_row": row,
            "prompt_sha256": digest(prompt),
            "prompt_tokens": prompt_len,
            "field": field,
            "finish_reason": reason,
            "points": marks,
        }

    args.out.mkdir(parents=True, exist_ok=True)
    failure = save_case("generic", case["row"], prompt, len(prompt_ids), ids, finish)
    result = {
        "source": "reconstructed_prediction_text",
        "tokenizer": str(args.tokenizer),
        "verified_4096_sha256": digest(known),
        "run_words": MIN_RUN,
        "first_word_char": starts[0],
        "first_word_number": len(text[: starts[0]].split()) + 1,
        "generic": failure,
        "control": None,
    }
    print(
        f"ONSET row={case['row']} field={field} char_offset={starts[0]} word_number={result['first_word_number']} target_position={onset}"
    )
    for phase, point in failure["points"].items():
        print("GENERIC", phase, json.dumps(point))

    with args.predictions.open() as stream:
        for row, line in enumerate(stream, 1):
            if not line.strip():
                continue
            prompt, reply, reason = messages(json.loads(line))
            if digest(prompt) in excluded or reason not in (None, "stop"):
                continue
            first_field = (
                "reasoning_content" if reply.get("reasoning_content") else "content"
            )
            if first_field != field:
                continue
            content = reply.get("content") or ""
            body = reply.get(field) or ""
            if (
                not body
                or not FINAL.search(content)
                or any(
                    first_run(reply.get(k) or "")
                    for k in ("reasoning_content", "content")
                )
            ):
                continue
            inputs = render_prompt(tokenizer, prompt)
            if len(inputs) >= targets["before"]:
                continue
            history = inputs + checked(tokenizer.encode(body, add_special_tokens=False))
            if len(history) <= stable:
                continue
            result["control"] = save_case(
                "control", row, prompt, len(inputs), history, reason
            )
            print("CONTROL", row, json.dumps(result["control"]["points"]))
            break
    if result["control"] is None:
        print(
            "CONTROL none: no eligible non-looping answer long enough at matching positions"
        )
    report = args.out / "positions.json"
    publish(report, json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print("REPORT", report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "predictions", "manifest", "tokenizer", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, local_files_only=True, trust_remote_code=True, use_fast=True
    )
    if not tokenizer.is_fast:
        raise ValueError("a local fast tokenizer with character offsets is required")
    prepare(args, tokenizer)


if __name__ == "__main__":
    main()
