"""Offline tests for SSE framing, token positions and request-scoped cancellation."""

import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from replay_gpqa_loops import read_stream


def frame(tokens=(), total=None, finish=None, text=""):
    entries = [{"bytes": list(t.encode())} for t in tokens]
    choice = {"delta": {"content": text}, "logprobs": {"content": entries},
              "finish_reason": finish}
    usage = {} if total is None else {"completion_tokens": total}
    return b"data: " + json.dumps({"choices": [choice], "usage": usage}).encode() + b"\n\n"


class StreamTest(unittest.TestCase):
    def read(self, data):
        self.result = {"rid": "one-rid"}
        self.opener = Mock()
        ack = io.BytesIO()
        ack.status = 200
        self.opener.open.return_value = ack
        raw = io.BytesIO()
        args = SimpleNamespace(repeat_words=3, url="http://localhost:10086/v1/chat/completions")
        read_stream(io.BytesIO(data), raw, self.result, args, self.opener)
        return self.result

    def test_split_words_batched_tokens_and_abort(self):
        first = frame(["x ge", "ner", "ic ge"], 3)
        second = frame(["neric", " generic", " y", "z"], 7)
        r = self.read(first + second)
        self.assertEqual((r["loop_start_token"], r["detected_at_token"], r["observed_tokens"]),
                         (1, 6, 7))
        self.assertEqual((r["repeated_word"], r["status"], r["finish_reason"]),
                         ("generic", "loop_cutoff", None))
        req = self.opener.open.call_args.args[0]
        self.assertEqual(json.loads(req.data), {"rid": "one-rid", "abort_all": False})

    def test_normal_end(self):
        r = self.read(frame(["ANSWER", ": D"], 2, text="ANSWER: D")
                      + frame(finish="stop") + b"data: [DONE]\n\n")
        self.assertEqual((r["status"], r["final_letter"], r["observed_tokens"]), ("ok", "D", 2))
        self.opener.open.assert_not_called()

    def test_incomplete_or_missing_positions(self):
        for data in (frame(["x"]), frame(["x"], 4), frame(text="x")):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.read(data)


if __name__ == "__main__":
    unittest.main()
