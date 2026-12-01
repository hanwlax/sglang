"""CPU integration test of the four-request long-prefill workflow with a fake server."""

import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import gpqa_long_prefill as gp
import torch
from test_activation_slices import probe


class LongPrefillTest(unittest.TestCase):
    def test_four_requests(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            source = root / "ids.json"
            source.write_text(
                json.dumps({"input_ids": [0], "output_ids": list(range(1, 4100))})
            )
            captures = []
            info = {
                "tp_size": 1,
                "ep_size": 1,
                "attn_dp_size": 1,
                "pp_size": 1,
                "nnodes": 1,
                "moe_a2a_backend": "ascend_ops",
                "model_path": "/int8",
                "quantization": "compressed-tensors",
                "chunked_prefill_size": 4096,
            }

            class Handler(BaseHTTPRequestHandler):
                def send_json(self, data):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps(data).encode())

                def do_GET(self):
                    self.send_json(info)

                def do_POST(self):
                    body = json.loads(
                        self.rfile.read(int(self.headers["content-length"]))
                    )
                    ids = body["input_ids"]
                    captures.append(ids)
                    n = len(ids)
                    path = root / body["rid"]
                    parallel = NS(
                        tp_size=1,
                        tp_rank=0,
                        attn_dp_size=1,
                        attn_tp_size=1,
                        moe_ep_size=1,
                        pp_size=1,
                    )
                    cap = probe.Capture(path, ids, parallel, 1)
                    x = torch.ones(n, 2)
                    if info["quantization"] == "fp8":
                        x += n / 4096 * 0.2
                    for stage in (
                        "layer.input",
                        "layer.output",
                        "attn0.local_output",
                        "attn1.local_output",
                        "dense0.output",
                        "dense1.output",
                        "moe.router_logits",
                        "moe.route_ids",
                        "moe.combine",
                        "moe.branch_with_identity",
                        "dense0.input",
                        "dense1.input",
                    ):
                        cap.save(stage, x.int() if stage.endswith("ids") else x)
                    (path / "DONE_TP0.json").write_text(
                        json.dumps(
                            dict(
                                schema=1,
                                tp=0,
                                **cap.identity,
                                topology=cap.topology,
                                layers=1,
                                stages=cap.stages,
                            )
                        )
                    )
                    self.send_json({"output_ids": [1]})

                def log_message(self, *args):
                    pass

            with (
                HTTPServer(("127.0.0.1", 0), Handler) as server,
                patch.object(gp.slices, "ROOT", root),
            ):
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    gp.prepare(NS(ids=source, work=work))
                    args = NS(
                        url=f"http://127.0.0.1:{server.server_port}",
                        tp=1,
                        timeout=10,
                        work=work,
                        label="int8",
                    )
                    gp.collect(args)
                    gp.collect(args)
                    args.label = "fp8"
                    info.update(model_path="/fp8", quantization="fp8")
                    gp.collect(args)
                finally:
                    server.shutdown()
                    thread.join()
            self.assertEqual([len(v) for v in captures], [2048, 4096] * 2)
            self.assertEqual(captures[:2], captures[2:])
            self.assertEqual(captures[0], captures[1][:2048])
            with redirect_stdout(io.StringIO()):
                gp.compare(NS(work=work))
            results = list(
                map(
                    json.loads,
                    (work / "length_comparison.jsonl").read_text().splitlines(),
                )
            )
            row = next(r for r in results if r["node"] == "L0_layer.output")
            self.assertAlmostEqual(row["delta_pp"], 10, places=4)
            source.write_text("[1,2,3]")
            with self.assertRaisesRegex(ValueError, "need >=4096"):
                gp.prepare(NS(ids=source, work=work))
            with self.assertRaisesRegex(ValueError, "chunked_prefill"):
                gp.check_capacity({"chunked_prefill_size": 512})

    def test_reconstructed_prediction(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prompt = [{"role": "user", "content": "question"}]
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    [
                        {
                            "case": "generic",
                            "row": 2,
                            "messages": prompt,
                            "prompt_sha256": gp.digest(prompt),
                        }
                    ]
                )
            )
            predictions = root / "predictions.jsonl"
            record = {
                "messages": prompt,
                "model_output": {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "done",
                                "reasoning_content": "long",
                            }
                        }
                    ]
                },
            }
            predictions.write_text("\n" + json.dumps(record) + "\n")
            tokenizer = NS(
                apply_chat_template=lambda *a, **kw: [1, 2],
                encode=lambda t, **kw: [3] * 4096 if t == "long" else [],
            )
            fake = NS(AutoTokenizer=NS(from_pretrained=lambda *a, **kw: tokenizer))
            args = NS(
                work=root / "work",
                ids=None,
                manifest=manifest,
                predictions=predictions,
                tokenizer=root,
                case="generic",
            )
            with patch.dict("sys.modules", {"transformers": fake}):
                gp.prepare(args)
                self.assertEqual(gp.fixed(args.work), [1, 2] + [3] * 4094)
                self.assertEqual(
                    gp.slices.read(args.work / "prefix.json")["source"],
                    "reconstructed_prediction_text",
                )
                record["messages"] = [{"role": "user", "content": "another question"}]
                predictions.write_text("\n" + json.dumps(record) + "\n")
                with self.assertRaisesRegex(ValueError, "different prompts"):
                    gp.prepare(args)


if __name__ == "__main__":
    unittest.main()
