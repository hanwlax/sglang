"""Check a streaming tool round trip and per-request prefix reuse on a local server."""

import argparse
import json
import time
import urllib.request
import uuid

TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_build",
        "description": "Return the current build ID for a project.",
        "parameters": {
            "type": "object",
            "properties": {"project": {"type": "string"}},
            "required": ["project"],
        },
    },
}


def chat(messages, rank):
    payload = {
        "model": "dsv41",
        "messages": messages,
        "tools": [TOOL],
        "temperature": 0,
        "max_tokens": 1024,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8001/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "X-Data-Parallel-Rank": str(rank)},
    )
    start = time.monotonic()
    first = usage = finish = None
    text = reasoning = name = arguments = call_id = ""
    with urllib.request.urlopen(req, timeout=300) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                text += delta.get("content") or ""
                reasoning += delta.get("reasoning_content") or ""
                for call in delta.get("tool_calls") or []:
                    if call.get("index", 0) != 0:
                        raise ValueError("Expected exactly one tool call")
                    call_id = call.get("id") or call_id
                    fn = call.get("function") or {}
                    name += fn.get("name") or ""
                    arguments += fn.get("arguments") or ""
                if first is None and (text or reasoning or name or arguments):
                    first = time.monotonic() - start
        else:
            raise ValueError("Stream closed before [DONE]")
    if not usage or first is None:
        raise ValueError("Missing usage or output")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    print(
        json.dumps(
            {
                "rank": rank,
                "prompt": usage["prompt_tokens"],
                "cached": cached,
                "generated": usage["completion_tokens"],
                "first_delta_ms": round(first * 1000),
                "total_ms": round((time.monotonic() - start) * 1000),
                "finish": finish,
            }
        )
    )
    message = {"role": "assistant", "content": text or None}
    if reasoning:
        message["reasoning_content"] = reasoning
    if name or arguments or call_id:
        message["tool_calls"] = [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ]
    return message, finish, cached


def run(rank, lines, allow_miss):
    # A fresh run ID separates trials without clearing other sessions' caches.
    context = "\n".join(f"module_{i}: unit tests passed." for i in range(lines))
    history = [
        {
            "role": "system",
            "content": f"Trial {uuid.uuid4()}. Project notes:\n{context}",
        },
        {
            "role": "user",
            "content": (
                "Call lookup_build exactly once for project alpha. "
                "After the tool responds, return only the build ID it gave you."
            ),
        },
    ]
    reply, finish, _ = chat(history, rank)
    if finish != "tool_calls" or not reply.get("tool_calls"):
        raise ValueError("Expected a structured tool call")
    call = reply["tool_calls"][0]
    fn = call["function"]
    if (
        not call["id"]
        or fn["name"] != "lookup_build"
        or json.loads(fn["arguments"]) != {"project": "alpha"}
    ):
        raise ValueError("Wrong tool, ID or arguments")
    build_id = uuid.uuid4().hex[:12]
    history.extend(
        [
            reply,
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({"build_id": build_id}),
            },
        ]
    )
    result, finish, cached = chat(history, rank)
    if finish != "stop" or result["content"] != build_id or result.get("tool_calls"):
        raise ValueError("Expected the exact build ID in the final response")
    if not allow_miss and (cached is None or cached < 128):
        raise ValueError("No full cached page reported on the tool-result turn")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--lines", type=int, default=128)
    parser.add_argument("--allow-miss", action="store_true")
    args = parser.parse_args()
    run(args.rank, args.lines, args.allow_miss)
