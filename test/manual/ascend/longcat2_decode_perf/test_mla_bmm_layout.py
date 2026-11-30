"""CPU regression for the actual optional LongCat weight-layout helper."""

import ast
import logging
import unittest
from types import SimpleNamespace

import torch
from check_mla_bmm_layout import SOURCE, load_layout_helper


class LayoutTest(unittest.TestCase):
    def test_values_shapes_and_default_layout(self):
        prepare = load_layout_helper()
        for dtype in (torch.bfloat16, torch.float32):
            fused = torch.arange(4 * 256 * 512, dtype=torch.float32).reshape(4, 256, 512).to(dtype)
            wk, wv = fused.split([128, 128], dim=1)
            baseline = (wk.transpose(1, 2).contiguous().transpose(1, 2),
                        wv.contiguous().transpose(1, 2))
            old = prepare(wk, wv)
            new = prepare(wk, wv, contiguous=True)
            for reference, before, after in zip(baseline, old, new):
                self.assertTrue(torch.equal(reference, before))
                self.assertEqual(reference.stride(), before.stride())
                self.assertTrue(torch.equal(before, after))
                self.assertTrue(after.is_contiguous())
                self.assertFalse(before.is_contiguous())

    def test_qk_and_v_equations(self):
        prepare = load_layout_helper()
        rng = torch.Generator().manual_seed(42)
        fused = torch.randn(4, 256, 512, generator=rng, dtype=torch.bfloat16)
        wk, wv = fused.split([128, 128], dim=1)
        old = prepare(wk, wv)
        new = prepare(wk, wv, contiguous=True)
        for dim, index in ((128, 0), (512, 1)):
            x = torch.randn(4, 4, dim, generator=rng).double()
            before = torch.bmm(x, old[index].double())
            after = torch.bmm(x, new[index].double())
            # CPU BLAS can use different accumulation orders for different
            # strides. Bound both FP64 dot products' forward rounding error.
            gamma = dim * torch.finfo(torch.float64).eps
            gamma /= 1 - gamma
            scale = torch.bmm(x.abs(), old[index].double().abs())
            self.assertTrue(((before - after).abs() <= 2 * gamma * scale).all())

    def test_loader_gate_default_and_other_platform(self):
        tree = ast.parse(SOURCE.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == "LongcatFlashForCausalLM")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                      and n.name == "post_load_weights")
        values = dict(torch=torch, _is_npu=True,
                      _prepare_longcat_mla_bmm_weights=load_layout_helper(),
                      bind_or_assign=lambda old, new: new,
                      deep_gemm_wrapper=SimpleNamespace(),
                      should_deepgemm_weight_requant_ue8m0=lambda **kwargs: False,
                      logger=logging.getLogger("layout_test"))
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(SOURCE), "exec"), values)
        for npu, flag in ((True, None), (True, False), (True, True), (False, True)):
            with self.subTest(npu=npu, flag=flag):
                values["_is_npu"] = npu
                config = SimpleNamespace(num_hidden_layers=1, mla_scale_q_lora=False,
                                         mla_scale_kv_lora=False)
                if flag is not None:
                    config.npu_mla_contiguous_bmm_weights = flag
                attns = [SimpleNamespace(
                    kv_b_proj=SimpleNamespace(weight=torch.ones(512, 512, dtype=torch.bfloat16)),
                    qk_nope_head_dim=128, v_head_dim=128, w_kc=None, w_vc=None,
                ) for _ in range(2)]
                owner = SimpleNamespace(config=config, quant_config=None,
                                        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attns)]))
                values["post_load_weights"](owner)
                for attn in attns:
                    self.assertEqual(attn.w_kc.is_contiguous(), bool(npu and flag))
                    self.assertEqual(attn.w_vc.is_contiguous(), bool(npu and flag))


if __name__ == "__main__":
    unittest.main()
