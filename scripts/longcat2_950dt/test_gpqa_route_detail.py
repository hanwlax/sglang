import unittest

import gpqa_route_detail as detail
import torch


class RouteDetailTest(unittest.TestCase):
    def test_cutoff_tie(self):
        scores = torch.arange(896.0).neg()
        scores[12] = scores[11]
        self.assertTrue(detail.cutoff(scores, list(range(11)) + [12])["topk_valid"])
        self.assertEqual(detail.rank_score(scores, 12)["rank_max"], 13)
        self.assertFalse(detail.cutoff(scores, list(range(11)) + [13])["topk_valid"])

    def test_map_and_ambiguous(self):
        ranks = []
        for ep in range(8):
            ranks.append(
                {
                    "mc2": {
                        "ep": ep,
                        "ffn": 768,
                        "copies": 128,
                        "input": torch.ones(1, 128),
                        "ids": torch.tensor([[99]]),
                        "mask": torch.tensor([ep in (0, 1)]),
                        "counts": torch.zeros(96, dtype=torch.long),
                        "expanded": torch.ones(2, 128),
                        "w2": torch.ones(2, 30),
                    }
                }
            )
        dest = ranks[1]["mc2"]
        dest["counts"][3] = 2
        dest["w2"][1] *= 2
        src = torch.ones(30)
        with self.assertRaisesRegex(ValueError, "unique W2"):
            detail.mc2_rows(ranks, {99: 0.1}, src)
        dest["expanded"][0] *= -1
        self.assertEqual(detail.mc2_rows(ranks, {99: 0.1}, src)[99][0], 2)

    def test_closure(self):
        a = torch.ones(30)
        pre = {784: a, 5: a}
        dec = {570: a * 2, 5: a * 0.5}
        out = detail.decompose(pre, dec, sum(pre.values()), sum(dec.values()))
        self.assertEqual(out["delta_closure_rms"], 0.0)
        self.assertEqual(out["group_rms"]["common_ffn"], 0.5)
        self.assertEqual(out["branch_delta_rms"], 0.5)
