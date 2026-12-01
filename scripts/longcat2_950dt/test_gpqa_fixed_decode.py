"""Exercise the request, graph witness, and paired report without an NPU."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import copy
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import gpqa_fixed_decode as cli
import torch
from test_activation_slices import probe


class FixedDecodeTest(unittest.TestCase):
    def test_capture_compare_and_reject_wrong_graph_input(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "fixed_decode"
            work.mkdir()
            ids = [i % 91 for i in range(4096)]
            label = "int8"

            def http(request, timeout):
                if isinstance(request, str):
                    info = {
                        "tp_size": 8,
                        "ep_size": 8,
                        "attn_dp_size": 1,
                        "pp_size": 1,
                        "nnodes": 1,
                        "moe_a2a_backend": "ascend_ops",
                        "model_path": label,
                        "quantization": {"int8": "compressed-tensors", "fp8": "fp8"}[
                            label
                        ],
                    }
                    return io.BytesIO(json.dumps(info).encode())
                body = json.loads(request.data)
                pos = len(body["input_ids"])
                self.assertEqual(body["input_ids"], ids[:pos])
                token = ids[pos]
                fb = NS(
                    rids=[body["rid"]],
                    seq_lens=torch.tensor([pos]),
                    forward_mode=NS(name="DECODE"),
                )
                for rank in range(8):
                    # The eager model sees its own batch view. The outer sampler
                    # only receives the output and never sees mutations to this view.
                    eager_fb = copy(fb)
                    eager_fb.forward_mode = NS(name="EXTEND")
                    original = torch.zeros(1, 91)
                    original[0, 5] = 1
                    out = NS(
                        next_token_logits=original, next_token_logits_vocab_shard=None
                    )
                    probe.force_prefill_token(
                        out, eager_fb, torch.tensor(ids[:pos]), torch.arange(pos), rank
                    )
                    first = out.next_token_logits.argmax(dim=-1).item()
                    self.assertEqual(first, token)
                    self.assertEqual(original.argmax().item(), 5)
                    successor = NS(
                        next_token_logits=original, next_token_logits_vocab_shard=None
                    )
                    probe.force_prefill_token(
                        successor, fb, torch.tensor([first]), torch.tensor([pos]), rank
                    )
                    second = successor.next_token_logits.argmax().item()
                    self.assertEqual(second, 5)
                    buf = {}
                    cap = probe.GraphSlices(buf, NS(tp_rank=rank), 8, 4)
                    x = torch.arange(4 * 40).float().reshape(4, 40)
                    for layer in range(8):
                        cap.layer = layer
                        for stage in cli.BOUNDARIES:
                            cap.save(stage, x.long() if stage == "moe.route_ids" else x)
                    x.fill_(-1)
                    self.assertTrue(
                        torch.equal(
                            buf["matrices"]["L0_attn0.local_output"], torch.arange(30)
                        )
                    )
                    buf["observed"] = [torch.tensor(v) for v in (first, pos, pos + 1)]
                    backend = NS(
                        _decode_runner=NS(raw_bs=1, bs=4),
                        _longcat_slices={"bucket": buf},
                    )
                    replay = probe.after_graph_replay(lambda *args, **kwargs: "result")
                    self.assertEqual(replay(backend, "bucket", fb), "result")
                return io.BytesIO(json.dumps({"output_ids": [first, second]}).encode())

            with (
                patch.object(probe, "GRAPH_DECODE", True),
                patch.object(probe, "ROOT", root),
                patch.object(cli.slices, "ROOT", root),
                patch.object(cli, "urlopen", http),
                redirect_stdout(io.StringIO()),
            ):
                for label in ("int8", "fp8"):
                    cli.capture(
                        NS(label=label, url="http://local", timeout=1), ids, work
                    )
                cli.compare(ids, work)
                rows = list(
                    map(
                        json.loads,
                        (work / "decode_comparison.jsonl").read_text().splitlines(),
                    )
                )
                self.assertEqual(
                    sum(r["node"].endswith("layer.output") for r in rows), 16
                )
                path = Path((work / "fp8-4096.path").read_text().strip())
                pt = path / "decode_TP5.pt"
                data = torch.load(pt, weights_only=True)
                data["token"] += 1
                torch.save(data, pt)
                with self.assertRaisesRegex(ValueError, "wrong graph inputs"):
                    cli.compare(ids, work)

    def test_partial_prefill_does_not_force(self):
        with tempfile.TemporaryDirectory() as td:
            rid = "lcdecode-int8-123456789abc"
            path = Path(td) / rid
            path.mkdir()
            (path / "request.json").write_text('{"input_ids":[1,2,3]}')
            (path / "target.json").write_text('{"token":9}')
            fb = NS(
                rids=[rid], seq_lens=torch.tensor([3]), forward_mode=NS(name="EXTEND")
            )
            original = torch.zeros(1, 10)
            out = NS(next_token_logits=original, next_token_logits_vocab_shard=None)
            with patch.object(probe, "ROOT", Path(td)):
                probe.force_prefill_token(
                    out, fb, torch.tensor([2, 3]), torch.tensor([1, 2]), 0
                )
            self.assertIs(out.next_token_logits, original)
            self.assertFalse((path / "PREFILL_TP0.json").exists())
