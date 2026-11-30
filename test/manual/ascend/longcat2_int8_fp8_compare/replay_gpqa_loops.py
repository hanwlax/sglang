"""Prepare the seven observed GPQA loop prompts and replay them via Chat Completions."""

import argparse
import hashlib
import http.client
import json
import re
import sys
import time
import urllib.error
import urllib.request
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


# The keys identify the observed failure, independently of JSONL row numbering.
WORDS = ("atomic", "stick", "hemiaminal", "generic", "glad", "terminal", "attached")
TAIL_RUN = re.compile(r"(?<!\S)(\S+)(?:\s+\1){7,}(?=\s|$)", re.I)
FINAL = re.compile(r"(?im)^\s*ANSWER:\s*\(?([A-D])\)?[.\s]*\Z")
POLICY = dict(max_tokens=131072, temperature=1.0, top_p=0.95, top_k=-1,
              reasoning_effort="max", stream=False)


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(messages):
    raw = json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def tail_stats(message):
    # Prefer the final visible answer. Some adapters keep all reasoning separately.
    for field in ("content", "reasoning_content"):
        text = (message.get(field) or "").rstrip()
        if not text:
            continue
        tail = text[-20000:]
        for m in TAIL_RUN.finditer(tail):
            # Allow one trailing partial word when the generation hits the limit.
            word = m[1].casefold()
            rest = tail[m.end():].strip().casefold()
            if not rest or word.startswith(rest):
                return word, len(m[0].split()), tail[-100:]
        return None, 0, tail[-100:]
    return None, 0, ""


def prepare(args):
    found = {}
    for row, line in enumerate(args.predictions.open(encoding="utf-8"), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        messages = record.get("messages", [])
        choices = (record.get("model_output") or {}).get("choices") or []
        assistant = next((m for m in reversed(messages) if m["role"] == "assistant"), {})
        reply = choices[0]["message"] if choices else assistant
        word, _, _ = tail_stats(reply)
        if word not in WORDS:
            continue
        prompt = list(messages)
        if prompt and prompt[-1]["role"] == "assistant":
            prompt.pop()
        if not prompt or prompt[-1]["role"] != "user":
            raise ValueError(f"row {row}: missing original user message")
        prompt = [{"role": m["role"], "content": m["content"]} for m in prompt]
        if word in found:
            raise ValueError(f"{word}: multiple matching rows ({found[word]['row']}, {row})")
        found[word] = dict(case=word, row=row, index=record.get("index"), messages=prompt,
                           prompt_sha256=digest(prompt))
        print(f"{word:10} row={row} index={record.get('index')} sha256={digest(prompt)[:12]}")
    missing = sorted(set(WORDS) - found.keys())
    if missing:
        raise ValueError(f"Missing loop tails in this predictions JSONL: {', '.join(missing)}")
    with args.manifest.open("x", encoding="utf-8") as f:
        json.dump([found[k] for k in WORDS], f, indent=2, ensure_ascii=False)


class WordRun:
    """Track whitespace-delimited words across generated token byte boundaries."""

    def __init__(self, threshold):
        self.threshold = threshold
        self.tokens = 0
        self.pending = bytearray()
        self.word_start = 0
        self.previous = None
        self.count = 0
        self.start = 0

    def delimiter(self):
        if not self.pending:
            return None
        word = bytes(self.pending)
        self.pending.clear()
        if word == self.previous:
            self.count += 1
        else:
            self.previous = word
            self.count = 1
            self.start = self.word_start
        if self.count == self.threshold:
            return dict(repeated_word=word.decode("utf-8", "replace"),
                        repeat_words=self.count, loop_start_token=self.start,
                        detected_at_token=self.tokens)
        return None

    def feed(self, data):
        self.tokens += 1
        for part in re.findall(rb"\s+|\S+", data):
            if part.isspace():
                hit = self.delimiter()
                if hit:
                    return hit
            else:
                if not self.pending:
                    self.word_start = self.tokens
                self.pending.extend(part)
        return None


def read_stream(resp, raw, result, args, opener):
    detector = WordRun(args.repeat_words)
    answer_tail = ""
    finish = None
    done = False
    usage = {}
    hit = None
    for line in resp:
        raw.write(line)
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        event = json.loads(data)
        if event.get("error"):
            raise ValueError(f"stream error: {event['error']}")
        usage.update(event.get("usage") or {})
        for choice in event.get("choices", []):
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            answer_tail = (answer_tail + (delta.get("content") or ""))[-2000:]
            entries = (choice.get("logprobs") or {}).get("content") or []
            if (delta.get("content") or delta.get("reasoning_content")) and not entries and not detector.tokens:
                raise ValueError("No per-token logprobs on first text delta; check server support")
            for entry in entries:
                token_bytes = entry.get("bytes")
                if not isinstance(token_bytes, list):
                    raise ValueError("Missing per-token bytes; cannot locate the loop")
                if hit is None:
                    hit = detector.feed(bytes(token_bytes))
                else:
                    detector.tokens += 1
            observed = (event.get("usage") or {}).get("completion_tokens")
            if entries and observed is not None and observed != detector.tokens:
                raise ValueError(f"Token coverage mismatch: stream={detector.tokens}, usage={observed}")
            if hit and not finish:
                if observed != detector.tokens:
                    raise ValueError("Loop detected without matching cumulative completion_tokens")
                result.update(hit, status="loop_cutoff", finish_reason=None,
                              observed_tokens=detector.tokens)
                raw.flush()
                abort = urllib.request.Request(
                    urllib.parse.urljoin(args.url, "/abort_request"),
                    data=json.dumps({"rid": result["rid"], "abort_all": False}).encode(),
                    headers={"Content-Type": "application/json"})
                with opener.open(abort, timeout=10) as ack:
                    result["abort_http"] = ack.status
                return
    if not done or finish not in {"stop", "length"}:
        raise ValueError(f"Incomplete stream: done={done}, finish_reason={finish}")
    if not detector.tokens:
        raise ValueError("No per-token entries in completed stream")
    hit = hit or detector.delimiter()
    if hit:
        result.update(hit)
    final = FINAL.search(answer_tail)
    result.update(status="ok", finish_reason=finish, observed_tokens=detector.tokens,
                  completion_tokens=usage.get("completion_tokens"),
                  final_letter=final[1].upper() if final else None)


def replay(case, args):
    name = case["case"]
    prefix = args.out / name
    body = dict(model=args.model, messages=case["messages"], **POLICY)
    streaming = args.action == "stream"
    if streaming:
        body.update(stream=True, logprobs=True, rid="gpqa-" + uuid.uuid4().hex,
                    stream_options={"include_usage": True, "continuous_usage_stats": True})
    save(prefix.with_suffix(".request.json"), body)
    req = urllib.request.Request(args.url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    result = dict(case=name, index=case["index"], prompt_sha256=case["prompt_sha256"])
    start = time.monotonic()
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if streaming:
            result["rid"] = body["rid"]
            with opener.open(req, timeout=args.timeout) as resp, prefix.with_suffix(".sse").open("wb") as raw:
                result["http_status"] = resp.status
                read_stream(resp, raw, result, args, opener)
            result["seconds"] = round(time.monotonic() - start, 1)
            return result
        with opener.open(req, timeout=args.timeout) as resp:
            raw = resp.read()
            result["http_status"] = resp.status
        prefix.with_suffix(".response.json").write_bytes(raw)
        payload = json.loads(raw)
        choice = payload["choices"][0]
        msg = choice["message"]
        word, count, tail = tail_stats(msg)
        final = FINAL.search(msg.get("content") or "")
        usage = payload.get("usage") or {}
        result.update(status="ok", finish_reason=choice.get("finish_reason"),
                      prompt_tokens=usage.get("prompt_tokens"),
                      completion_tokens=usage.get("completion_tokens"),
                      final_letter=final[1].upper() if final else None,
                      repeated_word=word, trailing_run_in_last_20k_chars=count, tail=tail)
    except urllib.error.HTTPError as exc:
        prefix.with_suffix(".http-error").write_bytes(exc.read())
        result.update(status="error", http_status=exc.code, error=str(exc))
    except (OSError, ValueError, KeyError, IndexError, TypeError, EOFError,
            http.client.HTTPException) as exc:
        result.update(status="error", error=repr(exc))
    result["seconds"] = round(time.monotonic() - start, 1)
    return result


def run(args):
    cases = json.loads(args.manifest.read_text(encoding="utf-8"))
    if [c["case"] for c in cases] != list(WORDS):
        raise ValueError("Expected the seven prepared cases in manifest order")
    for c in cases:
        if digest(c["messages"]) != c["prompt_sha256"]:
            raise ValueError(f"Changed prompt: {c['case']}")
    if args.case:
        cases = [c for c in cases if c["case"] in args.case]
    args.out.mkdir(parents=True, exist_ok=False)
    failed = False
    with (args.out / "summary.jsonl").open("x", encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            tasks = [pool.submit(replay, c, args) for c in cases]
            for task in as_completed(tasks):
                r = task.result()
                line = json.dumps(r, ensure_ascii=False)
                print(line, flush=True)
                f.write(line + "\n")
                f.flush()
                failed |= r["status"] == "error"
    return int(failed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("predictions", type=Path)
    prep.add_argument("manifest", type=Path)
    run_parser = argparse.ArgumentParser(add_help=False)
    run_parser.add_argument("manifest", type=Path)
    run_parser.add_argument("--out", required=True, type=Path)
    run_parser.add_argument("--case", action="append", choices=WORDS)
    run_parser.add_argument("--model", default="LongCat-2.0")
    run_parser.add_argument("--url", default="http://127.0.0.1:10086/v1/chat/completions")
    run_parser.add_argument("--timeout", type=int, default=10000)
    run_parser.add_argument("--workers", type=int, choices=[1, 2], default=2)
    sub.add_parser("run", parents=[run_parser])
    stream_parser = sub.add_parser("stream", parents=[run_parser])
    stream_parser.add_argument("--repeat-words", type=int, default=32)
    args = p.parse_args()
    if args.action == "stream" and args.repeat_words < 2:
        p.error("--repeat-words must be at least 2")
    sys.exit(prepare(args) if args.action == "prepare" else run(args))
