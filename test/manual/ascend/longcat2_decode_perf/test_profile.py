"""CPU tests for profile admission and overlapping task accounting."""

import asyncio
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from aiohttp import web
from profile_summary import summarize
from run import ProfileTrigger, main


class ProfileTest(unittest.IsolatedAsyncioTestCase):
    async def test_capture_waits_for_every_request(self):
        posted = []

        class Response:
            status = 200

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def text(self):
                return "Start profiling."

            def raise_for_status(self):
                pass

        class Session:
            def post(self, url, json):
                posted.append((url, json))
                return Response()

        with tempfile.TemporaryDirectory() as folder:
            ids = [f"req{i}" for i in range(32)]
            trigger = ProfileTrigger(ids, 128)
            record = Path(folder) / "request.json"
            task = asyncio.create_task(trigger.capture(Session(), "http://test", Path("/server/profile"), 4, record))
            for rid in ids[:-1]:
                trigger.update(rid, 128)
            trigger.update(ids[-1], 127)
            await asyncio.sleep(0)
            self.assertFalse(posted)
            trigger.update(ids[-1], 128)
            await task
            self.assertEqual(len(posted), 1)
            self.assertEqual(posted[0][0], "http://test/start_profile")
            self.assertEqual(posted[0][1]["num_steps"], 4)
            self.assertNotIn("start_step", posted[0][1])
            evidence = json.loads(record.read_text())
            self.assertEqual(min(evidence["completion_tokens_at_trigger"].values()), 128)

    async def test_streaming_run_triggers_profile_and_preserves_results(self):
        started = asyncio.Event()
        calls = []

        async def info(request):
            return web.json_response({"tp_size": 8, "attn_dp_size": 8, "ep_size": 1,
                                      "max_running_requests": 32})

        async def profile(request):
            calls.append(await request.json())
            started.set()
            return web.Response(text="Start profiling.")

        async def generate(request):
            body = await request.json()
            length = body["sampling_params"]["max_new_tokens"]
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for count in ([1, 2] if length == 2 else [128, 1024]):
                if count == 1024:
                    await asyncio.wait_for(started.wait(), 10)
                meta = {"completion_tokens": count, "cached_tokens": 65408,
                        "finish_reason": {"type": "length"} if count == length else None}
                await response.write(b"data: " + json.dumps({"meta_info": meta}).encode() + b"\n\n")
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application(client_max_size=4 * 1024**2)
        app.router.add_get("/get_server_info", info)
        app.router.add_get("/get_model_info", info)
        app.router.add_post("/generate", generate)
        app.router.add_post("/start_profile", profile)
        runner = web.AppRunner(app)
        await runner.setup()
        server = await asyncio.get_running_loop().create_server(runner.server, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
                root = Path(folder)
                prefix = [1] * 65536
                digest = hashlib.sha256(json.dumps(prefix, separators=(",", ":")).encode()).hexdigest()
                (root / "prefix.json").write_text(json.dumps(prefix))
                (root / "manifest.json").write_text(json.dumps({"prefix_sha256": digest}))
                rows = [{"input_ids": prefix, "routed_dp_rank": i // 4, "stream": True,
                         "sampling_params": {"max_new_tokens": 1024}} for i in range(32)]
                (root / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
                args = SimpleNamespace(data=root, out=root / "out", timeout=20, ep_size=1,
                                       page_size=128, url=f"http://127.0.0.1:{port}",
                                       profile_dir=root / "profile", profile_after_tokens=128,
                                       profile_steps=4)
                await asyncio.wait_for(main(args), 20)
                summary = json.loads((args.out / "summary.json").read_text())
                self.assertEqual(summary["requests"], 32)
                self.assertEqual(summary["errors"], [])
                self.assertTrue(summary["cache_verified"])
                self.assertEqual(summary["latency_run_kind"], "profile_overhead_included")
                self.assertEqual(len(calls), 1)
        finally:
            server.close()
            await server.wait_closed()
            await runner.cleanup()


class SummaryTest(unittest.TestCase):
    def check_csv(self, contents):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "kernel_details.csv"
            path.write_text(contents)
            return summarize(path, 20)

    def test_overlap_and_device_separation(self):
        results = self.check_csv("Name,Type,Duration(us),Start Time(us),Device_id\n"
                                 "Matmul,AI_CORE,100,0,0\n"
                                 "HCCL,COMM,100,50,0\n"
                                 "Matmul,AI_CORE,200,0,1\n")
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["summed_task_ms"], 0.2)
        self.assertEqual(results[0]["task_interval_union_ms"], 0.15)
        self.assertEqual(results[0]["task_timeline_span_ms"], 0.15)

    def test_aggregate_fallback_and_reject_unknown_units(self):
        result = self.check_csv("OP Type,Count,Total Time(us)\nMatmul,4,100\n")[0]
        self.assertEqual(result["top_ops"][0]["mean_us"], 25)
        for contents in ("Name,Duration(ms)\nA,1\n", "Name,Duration(us)\nA,nan\n"):
            with self.assertRaises(ValueError):
                self.check_csv(contents)


if __name__ == "__main__":
    unittest.main()
