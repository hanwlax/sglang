"""K3 TorchSpec MLA checkpoint and ModelSlim QuaRot boundaries."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from sglang.srt.configs.model_config import AttentionArch, ModelConfig
from sglang.srt.hardware_backend.npu.dspark_quarot import (
    build_dspark_quarot_config,
    dspark_quarot_scope,
)
from sglang.srt.layers.quantization.modelslim.modelslim import ModelSlimConfig
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_loader.loader import _load_validated_weights
from sglang.srt.models import kimi_k3
from sglang.srt.models.dspark import K3DSparkModel
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestK3DSpark(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cuda", tp_size=1), role="test")
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.rotation = torch.eye(16).roll(1, dims=1)
        save_file({"global_rotation": self.rotation}, self.root / "q.safetensors")
        self.quant = ModelSlimConfig(
            {
                "optional": {
                    "quarot": {"rotation_map": {"global_rotation": "q.safetensors"}}
                },
                "mm_projector.rot_proj.weight": "FLOAT",
            }
        )

    def _draft(self):
        # Five captures of a 93-layer target, independent of draft depth.
        cfg = dict(
            architectures=["K3DSparkModel"],
            model_type="k3_dspark",
            hidden_size=16,
            target_hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            q_lora_rank=16,
            kv_lora_rank=8,
            qk_nope_head_dim=8,
            qk_rope_head_dim=8,
            v_head_dim=8,
            vocab_size=64,
            draft_vocab_size=64,
            rms_norm_eps=1e-5,
            max_position_embeddings=128,
            rope_theta=50000.0,
            target_layer_ids=[2, 23, 47, 71, 89],
            num_target_layers=5,
            target_num_hidden_layers=93,
            mask_token_id=63,
            markov_head_type="vanilla",
            markov_rank=4,
        )
        (self.root / "config.json").write_text(json.dumps(cfg))
        model_config = ModelConfig(
            str(self.root),
            is_draft_model=True,
            speculative_algorithm="DSPARK",
            quantization="modelslim",
        )
        self.assertIsNone(model_config.quantization)
        self.assertEqual(model_config.attention_arch, AttentionArch.MLA)
        plan = build_dspark_quarot_config(
            device="npu",
            enabled=False,
            k3_mla=True,
            target_model_config=SimpleNamespace(
                model_path=str(self.root),
                hf_text_config=SimpleNamespace(hidden_size=16),
            ),
            target_model=SimpleNamespace(quant_config=self.quant),
        )
        with (
            dspark_quarot_scope(plan),
            patch("sglang.srt.models.dspark.is_npu", return_value=True),
        ):
            return K3DSparkModel(model_config.hf_config)

    def test_original_draft_coordinates_survive_loading_and_reload(self):
        draft = self._draft()
        self.assertEqual(
            draft.layers[0].self_attn.attn_mqa.attn_type, AttentionType.ENCODER_ONLY
        )
        self.assertEqual(draft.num_context_features, 5)
        checkpoint = {
            "context_proj.weight": torch.randn(16, 80),
            "context_norm.weight": torch.randn(16),
            "final_norm.weight": torch.randn(16),
            "embed_tokens.weight": torch.randn(64, 16),
            "lm_head.weight": torch.randn(64, 16),
        }
        for name, param in draft.named_parameters():
            if name.startswith(("layers.", "markov_head.", "confidence_head.")):
                checkpoint[name] = torch.randn_like(param)
        inputs = torch.randn(3, 5, 16)
        expected = inputs.flatten(1) @ checkpoint["context_proj.weight"].T
        for _ in range(2):
            _load_validated_weights(draft, checkpoint.items())
            actual = draft.fc((inputs @ self.rotation).flatten(1))
            torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            draft.hidden_norm.weight, checkpoint["context_norm.weight"]
        )
        torch.testing.assert_close(draft.norm.weight, checkpoint["final_norm.weight"])
        for key in ("embed_tokens.weight", "lm_head.weight"):
            torch.testing.assert_close(draft.get_parameter(key)[:64], checkpoint[key])

    def test_missing_separate_head_is_rejected(self):
        draft = self._draft()
        with self.assertRaisesRegex(ValueError, "lm_head.weight"):
            draft.load_weights([("embed_tokens.weight", torch.randn(64, 16))])

    def test_vision_uses_exported_rotation_after_norm(self):
        config = SimpleNamespace(
            language_only=False,
            language_model_only=False,
            encoder_only=True,
            vision_config=SimpleNamespace(
                vt_hidden_size=4,
                merge_kernel_size=(1, 1),
                text_hidden_size=16,
                projector_ln_eps=1e-5,
            ),
        )
        with patch.object(
            kimi_k3, "KimiK3VisionTower", return_value=torch.nn.Identity()
        ):
            model = kimi_k3.KimiK3ForConditionalGeneration(config, self.quant)
        with self.assertRaisesRegex(ValueError, "rot_proj"):
            _load_validated_weights(model, [])
        _load_validated_weights(
            model, [("mm_projector.rot_proj.weight", self.rotation.T)]
        )
        projector = model.mm_projector
        x = torch.randn(3, 4)
        torch.testing.assert_close(
            projector(x), projector.post_norm(projector.proj(x)) @ self.rotation
        )

    def test_raw_prefix_is_a_snapshot_before_the_next_bank_read(self):
        model = SimpleNamespace(dspark_capture_raw_prefix=True)
        batch = SimpleNamespace()
        x = torch.randn(4, 16)
        original = x.clone()
        kimi_k3.residual_batch.set_written(x, batch)
        captured = kimi_k3.KimiK3LinearModel._dspark_capture_stream(model, 2, x, batch)
        x.zero_()
        torch.testing.assert_close(captured, original)


if __name__ == "__main__":
    unittest.main()
