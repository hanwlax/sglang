"""Unit tests for LongCat-Flash router GEMM dispatch to the HPC-Ops bf16xfp32 kernel."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.models.longcat_flash import (  # noqa: E402
    LongcatFlashMoE,
    LongcatFlashRouter,
)
from sglang.srt.runtime_context import get_context, get_exec, get_parallel  # noqa: E402

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _longcat_config(hidden_size, n_routed_experts, *, router_bias=False):
    return SimpleNamespace(
        hidden_size=hidden_size,
        n_routed_experts=n_routed_experts,
        router_bias=router_bias,
    )


class TestLongcatFlashMoE(CustomTestCase):
    def test_identity_routes_reach_mc2_only_in_decode(self):
        """Prefill splits out the identity residual; MC2 consumes the raw top-k."""
        module = "sglang.srt.models.longcat_flash"
        config = SimpleNamespace(
            **vars(_longcat_config(hidden_size=4, n_routed_experts=4)),
            moe_topk=3,
            zero_expert_num=3,
            zero_expert_type="identity",
            routed_scaling_factor=2.0,
            rounter_params_dtype="float32",
            hidden_act="silu",
            moe_intermediate_size=4,
        )
        x = torch.ones(2, 4)
        ids = torch.tensor([[0, 4, 5], [6, 5, 4]])
        weights = torch.tensor([[0.5, 0.25, 0.25], [0.25, 0.25, 0.5]])
        experts = Mock(return_value=x)
        topk = Mock(side_effect=lambda *args: (weights, ids.clone(), None))
        with (
            get_context().override_server_args(model_path="dummy", device="cpu"),
            get_parallel().override(tp_size=1),
            patch(f"{module}._is_npu", True),
            patch(f"{module}.get_moe_a2a_backend") as backend,
            patch(f"{module}.LongcatFlashRouter"),
            patch(f"{module}.TopK", return_value=topk),
            patch(f"{module}.get_moe_impl_class", return_value=lambda **kw: experts),
            patch(f"{module}.zero_experts_compute_triton") as split_identity,
            patch(f"{module}.get_is_extend_in_batch") as is_extend,
        ):
            backend.return_value.is_ascend_ops.return_value = True
            backend.return_value.is_deepep.return_value = False
            moe = LongcatFlashMoE(config, layer_id=0)
            experts.dispatcher.enable_mc2_copy_experts.assert_called_once_with(3)
            is_extend.return_value = False
            _, residual = moe(x)
            self.assertIsNone(residual)
            split_identity.assert_not_called()
            routes = experts.call_args.args[1]
            torch.testing.assert_close(routes.topk_ids, ids)
            torch.testing.assert_close(routes.topk_weights, 2 * weights)

            def split_on_cpu(
                *,
                expert_indices,
                expert_scales,
                num_experts,
                zero_expert_type,
                hidden_states,
                identity_mask_value,
            ):
                identity = expert_indices >= num_experts
                residual = (expert_scales * identity).sum(dim=1, keepdim=True)
                expert_indices.masked_fill_(identity, identity_mask_value)
                expert_scales.masked_fill_(identity, 0)
                return hidden_states * residual

            is_extend.return_value = True
            split_identity.side_effect = split_on_cpu
            _, residual = moe(x)
            torch.testing.assert_close(residual, x * torch.tensor([[1.0], [2.0]]))
            routes = experts.call_args.args[1]
            self.assertEqual(routes.topk_ids.tolist(), [[0, 0, 0], [0, 0, 0]])
            self.assertEqual(routes.topk_weights.tolist(), [[1, 0, 0], [0, 0, 0]])


class TestLongcatFlashRouterHpcGemm(CustomTestCase):
    def test_zero_experts_reject_placement_before_loading_expert_weights(self):
        """Identity expert IDs cannot index routed-only placement tables."""
        config = SimpleNamespace(
            routed_scaling_factor=1.0,
            n_routed_experts=4,
            moe_topk=2,
            zero_expert_num=2,
            zero_expert_type="identity",
            rounter_params_dtype="float32",
            hidden_act="silu",
        )
        with get_context().override_server_args(model_path="dummy", device="cpu"):
            for algorithm in ("static", "dynamic", "fake", "lp"):
                with (
                    self.subTest(algorithm=algorithm),
                    get_exec().moe.override(ep_dispatch_algorithm=algorithm),
                    self.assertRaisesRegex(ValueError, "LongCat zero experts"),
                ):
                    LongcatFlashMoE(config=config, layer_id=0)

            with (
                get_exec().moe.override(ep_dispatch_algorithm=None),
                get_parallel().override(tp_size=1),
                patch(
                    "sglang.srt.models.longcat_flash.LongcatFlashRouter",
                    side_effect=RuntimeError("placement admitted"),
                ),
                self.assertRaisesRegex(RuntimeError, "placement admitted"),
            ):
                LongcatFlashMoE(config=config, layer_id=0)

    def _assert_uses_classifier(self, router, hidden_size):
        hidden_states = torch.randn((4, hidden_size), dtype=torch.bfloat16)
        expected = torch.randn((4, router.n_routed_experts), dtype=torch.float32)

        with (
            patch(
                "sglang.srt.models.longcat_flash.linear_bf16_fp32",
                side_effect=AssertionError("unexpected hpc kernel dispatch"),
            ),
            patch.object(
                router.classifier,
                "forward",
                return_value=(expected, None),
            ) as mock_classifier,
        ):
            out = router(hidden_states)

        self.assertIs(out, expected)
        mock_classifier.assert_called_once()
        self.assertEqual(mock_classifier.call_args.args[0].dtype, torch.float32)

    def test_unbenchmarked_shape_uses_classifier(self):
        router = LongcatFlashRouter(
            _longcat_config(4096, 256),
            zero_expert_num=128,
            rounter_params_dtype=torch.float32,
        )

        self._assert_uses_classifier(router, hidden_size=4096)

    def test_router_bias_uses_classifier(self):
        router = LongcatFlashRouter(
            _longcat_config(6144, 512, router_bias=True),
            zero_expert_num=256,
            rounter_params_dtype=torch.float32,
        )

        self._assert_uses_classifier(router, hidden_size=6144)


if __name__ == "__main__":
    unittest.main()
