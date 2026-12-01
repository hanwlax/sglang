"""CPU regression for sharded token rows, expert permutes, report and viewer."""

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import activation_slices as cli
import screen_prefill
import torch
from view_matrix import Matrices

SOURCE = (
    Path(__file__).resolve().parents[2] / "python/sglang/srt/models/longcat_slices.py"
)
spec = importlib.util.spec_from_file_location("capture", SOURCE)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class ActivationSlicesTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ids = list(range(64))

    def cap(self, name, rank=1):
        path = self.root / name
        (path / "full").mkdir(parents=True, exist_ok=True)
        parallel = NS(
            tp_size=2,
            tp_rank=rank,
            attn_dp_size=1,
            attn_tp_size=2,
            moe_ep_size=2,
            pp_size=1,
        )
        return probe.Capture(path, self.ids, parallel, 1)

    def test_shard_and_viewer(self):
        cap = self.cap("slice")
        x = torch.arange(32 * 64).view(32, 64).float()
        cap.save("large", x)
        x.zero_()
        matrix, meta = Matrices(root=cap.path).load("0")
        self.assertEqual(meta["rows"], list(range(44, 64)))
        self.assertEqual(matrix.shape, (20, 30))
        self.assertEqual(matrix[0, 0].item(), 12 * 64)
        self.assertEqual(matrix.untyped_storage().nbytes(), 20 * 30 * 4)
        first = self.cap("slice", 0)
        first.save("large", x)
        self.assertFalse(cli.matrix_path(first.path, "L0_large", 0).exists())

    @patch("torch.distributed.get_process_group_ranks", return_value=[0, 1])
    def test_expert_maps(self, _):
        cap = self.cap("experts")
        ids = torch.zeros(64, 1, dtype=torch.int32)
        weights = torch.ones_like(ids, dtype=torch.float)
        weights[62] = 0
        reverse = torch.arange(63, -1, -1, dtype=torch.int32)
        config = NS(moe_ep_rank=1, num_local_experts=8)
        state = NS(
            topk_ids=ids,
            topk_weights=weights,
            row_sizes=[32, 32],
            group=None,
            expanded_row_idx=reverse,
        )
        groups = cap.expert_map(state, config)
        self.assertEqual(groups[8][-1], (63, 0))
        self.assertNotIn((62, 1), groups[8])
        cap.expert_values(groups, "w2", torch.arange(64 * 40).reshape(64, 40))
        data = torch.load(
            cli.matrix_path(cap.path, "L0_moe.expert8.w2", 1), weights_only=True
        )
        self.assertEqual(data["tensor"][-1, 1].item(), 1)
        state = NS(
            topk_ids=ids[:32] + 8,
            topk_weights=weights[:32],
            group=None,
            expanded_row_idx=torch.arange(31, -1, -1),
            input_splits=[0, 32],
            output_splits=[0, 32],
            local_expanded_row_idx=torch.arange(31, -1, -1),
        )
        with patch(
            "torch.distributed.all_to_all_single",
            side_effect=lambda out, src, *a, **kw: out.copy_(src),
        ):
            groups = cap.expert_map(state, config)
        self.assertEqual(groups[8], [(i, i - 32) for i in range(44, 64)])

    def test_report(self):
        for side in ("int8", "fp8"):
            for rank in (0, 1):
                cap = self.cap(f"lcslice-{side}-test", rank)
                for stage in (
                    "layer.input",
                    "layer.output",
                    "attn0.local_output",
                    "attn1.local_output",
                    "dense0.output",
                    "dense1.output",
                    "moe.router_logits",
                    "moe.route_ids",
                    "moe.route_weights",
                    "moe.combine",
                    "moe.branch_with_identity",
                    "dense0.input",
                    "dense1.input",
                ):
                    x = torch.full((32, 2), 0.0032 if side == "int8" else 0.0033)
                    if stage.endswith("ids"):
                        x = torch.tensor([1, 2] if side == "int8" else [2, 1]).expand(
                            32, 2
                        )
                    if stage.endswith("weights"):
                        x = torch.tensor(
                            [0.2, 0.8] if side == "int8" else [0.8, 0.2]
                        ).expand(32, 2)
                    cap.save(stage, x)
                (cap.path / f"DONE_TP{rank}.json").write_text(
                    json.dumps(
                        dict(
                            schema=1,
                            tp=rank,
                            **cap.identity,
                            layers=1,
                            stages=cap.stages,
                            topology=cap.topology,
                        )
                    )
                )
            (cap.path / "server.json").write_text("{}")
            (cap.path / "request.json").write_text(json.dumps({"input_ids": self.ids}))
        with redirect_stdout(io.StringIO()) as output:
            cli.compare(
                NS(
                    int8=self.root / "lcslice-int8-test",
                    fp8=self.root / "lcslice-fp8-test",
                )
            )
        rows = {r["node"]: r for r in map(json.loads, output.getvalue().splitlines())}
        self.assertAlmostEqual(
            rows["L0_layer.output"]["relative_l2"], 0.03125, places=5
        )
        self.assertEqual(rows["L0_moe.route_weights"]["relative_l2"], 0)
        self.assertEqual(rows["L0_moe.route_ids"]["unequal_slots"], 40)
        self.assertEqual(rows["L0_moe.route_ids"]["equal_id_sets"], 20)
        left, right = self.root / "lcslice-int8-test", self.root / "lcslice-fp8-test"
        options = NS(int8=left, fp8=right, rtol=0.02, peak_rtol=1, atol=1e-5, top=3)
        with redirect_stdout(io.StringIO()) as summary:
            screen_prefill.screen(options)
        self.assertIn("FIRST_FLAGGED_BLOCK 0", summary.getvalue())
        self.assertIn("changed_sets=0/20", summary.getvalue())
        records = [
            json.loads(line)
            for line in (right / "prefill_screen.jsonl").read_text().splitlines()
        ]
        record = next(r for r in records if r["node"] == "L0_layer.output")
        self.assertEqual(record["flags"], ["RMS"])
        self.assertEqual(screen_prefill.assess(record, 0.1, 1, 1e-5)[0], [])
        record.update(base_rms=0.0, rms_error=1e-6, max_abs=2e-4)
        self.assertEqual(screen_prefill.assess(record, 0.1, 1, 1e-5)[0], ["PEAK"])
        record.update(nonfinite=1, elements=1)
        del record["base_rms"]
        self.assertEqual(screen_prefill.assess(record, 0.1, 1, 1e-5)[0], ["NONFINITE"])
        self.assertIsNone(cli.metrics(torch.zeros(1), torch.ones(1))["relative_l2"])


if __name__ == "__main__":
    unittest.main()
