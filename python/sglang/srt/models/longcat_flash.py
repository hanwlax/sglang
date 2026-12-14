# Apache License, Version 2.0:
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# MIT License:
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import concurrent.futures
import json
import logging
import re
from collections import defaultdict
from copy import copy
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Tuple

import torch
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm.bf16_fp32 import (
    linear_bf16_fp32,
    mark_hpc_bf16xfp32_gemm_enabled,
)
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.srt.configs.longcat_flash import LongcatFlashConfig
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.dp_attention import (
    get_is_extend_in_batch,
    is_dp_attention_enabled,
)
from sglang.srt.layers.layer_boundary import (
    append_stages,
    declare_attn,
    declare_ffn,
    layer_stack,
)
from sglang.srt.layers.layer_boundary.ops import move_rows
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layer_boundary.residual.add_norm import NORM_QUANT_READOUT, NORM_READOUT
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.ep_moe.layer import DeepEPMoE, get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK
from sglang.srt.layers.moe.utils import (
    filter_moe_weight_param_global_expert,
    get_moe_a2a_backend,
)
from sglang.srt.layers.n_gram_embedding import NgramEmbedding
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8_utils import (
    block_quant_dequant,
    block_quant_to_tensor_quant,
    channel_quant_to_tensor_quant,
    normalize_e4m3fn_to_e4m3fnuz,
    requant_weight_ue8m0_inplace,
)
from sglang.srt.layers.quantization.int8_utils import (
    block_dequant as int8_block_dequant,
)
from sglang.srt.layers.utils.common import add_prefix, get_layer_id
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.utils import (
    maybe_executor_submit,
    should_async_load,
    should_deepgemm_weight_requant_ue8m0,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA
from sglang.srt.models.utils import bind_or_assign
from sglang.srt.runtime_context import (
    get_exec,
    get_forward,
    get_parallel,
    get_stream,
)
from sglang.srt.utils import (
    BumpAllocator,
    cpu_has_amx_support,
    get_bool_env_var,
    get_device_sm,
    is_cpu,
    is_cuda,
    is_hip,
    is_npu,
)

_is_hip = is_hip()
_is_cuda = is_cuda()
_is_npu = is_npu()
_is_fp8_fnuz = is_fp8_fnuz()
_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip
_is_cpu_amx_available = cpu_has_amx_support()
_is_cpu = is_cpu()
_device_sm = get_device_sm()

if _is_npu:
    from sgl_kernel_npu.moe.zero_experts_compute_identity import (
        zero_experts_compute_identity_triton as zero_experts_compute_triton,
    )
else:
    from sglang.kernels.ops.moe.ep_moe_kernels import zero_experts_compute_triton

if _is_cuda:
    from sglang.kernels.ops.quantization.awq_dequantize import awq_dequantize
elif _is_cpu and _is_cpu_amx_available:
    pass
elif _is_hip:
    from sglang.kernels.ops.quantization.awq_triton import (
        awq_dequantize_triton as awq_dequantize,
    )
else:
    pass

logger = logging.getLogger(__name__)

# Minimum m (num_tokens) from which the JIT bf16xfp32 router GEMM beats
# cublas, benchmarked per router shape (hidden_size, n_routed_experts) on H200.
_LONGCAT_FLASH_ROUTER_HPC_GEMM_MIN_M = {
    # LongCat-Flash-Chat-FP8: 6144 hidden size, 512 routed experts + 256 zero experts.
    (6144, 768): 64,
    # LongCat-Flash-Lite-FP8: 3072 hidden size, 256 routed experts + 128 zero experts.
    (3072, 384): 128,
}


class LongcatFlashMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        reduce_results: bool = False,
        prefix: str = "",
        npu_prepack_weights: bool = False,
        npu_down_proj_nz: bool = False,
    ) -> None:
        super().__init__()
        parallel_group = (
            "replicated" if get_parallel().moe_dense_tp_size == 1 else None
        )
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            parallel_group=parallel_group,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            parallel_group=parallel_group,
            prefix=add_prefix("down_proj", prefix),
        )
        if _is_npu and npu_prepack_weights:
            self.gate_up_proj.npu_mxfp8_weight_layout = "nz"
            self.down_proj.npu_mxfp8_weight_layout = "nz" if npu_down_proj_nz else "nd"
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        self.act_fn = SiluAndMul()

    def forward(self, x, *, fuse_swiglu_mxfp8: bool = False):
        gate_up, _ = self.gate_up_proj(x)
        if fuse_swiglu_mxfp8 and gate_up.shape[0] > 0:
            x = torch.ops.npu.npu_swiglu_mx_quant(
                gate_up, activate_left=True, dst_type=24
            )
        else:
            x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class LongcatFlashRouter(nn.Module):
    def __init__(
        self,
        config,
        zero_expert_num=0,
        rounter_params_dtype=torch.float32,
        prefix: str = "",
    ):
        super().__init__()
        self.n_routed_experts = config.n_routed_experts
        self.n_routed_experts = self.n_routed_experts + zero_expert_num
        self.rounter_params_dtype = rounter_params_dtype
        self.classifier = ReplicatedLinear(
            config.hidden_size,
            self.n_routed_experts,
            bias=config.router_bias,
            params_dtype=rounter_params_dtype,
            quant_config=None,
            prefix=add_prefix("classifier", prefix),
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros((self.n_routed_experts), dtype=rounter_params_dtype)
        )
        self.hpc_kernel_min_m = _LONGCAT_FLASH_ROUTER_HPC_GEMM_MIN_M.get(
            (config.hidden_size, self.n_routed_experts)
        )
        if (
            self.hpc_kernel_min_m is not None
            and self.rounter_params_dtype == torch.float32
            and self.classifier.bias is None
        ):
            mark_hpc_bf16xfp32_gemm_enabled()

    def forward(self, hidden_states):
        if (
            self.hpc_kernel_min_m is not None
            and self.rounter_params_dtype == torch.float32
            and self.classifier.bias is None
        ):
            return linear_bf16_fp32(
                hidden_states,
                self.classifier.weight,
                hpc_kernel_min_m=self.hpc_kernel_min_m,
            )
        logits, _ = self.classifier(hidden_states.to(self.rounter_params_dtype))
        return logits


class LongcatFlashMoE(nn.Module):
    def __init__(
        self,
        config: LongcatFlashConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.routed_scaling_factor = config.routed_scaling_factor
        self.num_experts = config.n_routed_experts
        self.top_k = config.moe_topk
        self.zero_expert_num = config.zero_expert_num
        self.zero_expert_type = config.zero_expert_type
        self.fixed_moe_routing = getattr(config, "fixed_moe_routing", False)
        self.register_buffer("reference_router_weight", None, persistent=False)
        self.register_buffer("reference_router_bias", None, persistent=False)
        self.register_buffer("reference_compute_ids", None, persistent=False)
        self.register_buffer("reference_router_high", None, persistent=False)
        self.register_buffer("reference_router_low", None, persistent=False)
        if getattr(config, "fixed_moe_reference_router_path", None) and not self.fixed_moe_routing:
            raise ValueError("Reference router weighting needs fixed local MoE routing")
        if self.fixed_moe_routing and not (
            _is_npu
            and self.zero_expert_num > 0
            and self.zero_expert_type == "identity"
            and self.top_k == self.num_experts + self.zero_expert_num
            and get_parallel().moe_dp_size > 1
            and get_parallel().moe_ep_size == get_parallel().moe_tp_size == 1
            and get_moe_a2a_backend().is_none()
        ):
            raise ValueError("Fixed LongCat expert routing requires replicated NPU MoE with all experts selected")
        if (
            self.zero_expert_num > 0
            and get_exec().moe.ep_dispatch_algorithm is not None
        ):
            raise ValueError(
                "LongCat zero experts do not support expert placement remapping. "
                "Disable EPLB, redundant experts, custom expert placement, and "
                "--ep-dispatch-algorithm for this model."
            )

        if config.rounter_params_dtype == "float32":
            self.rounter_params_dtype = torch.float32
        else:
            self.rounter_params_dtype = torch.bfloat16

        self.tp_size = get_parallel().tp_size

        if self.tp_size > config.n_routed_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.n_routed_experts}."
            )

        if config.hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {config.hidden_act}. "
                "Only silu is supported for now."
            )

        self.router = LongcatFlashRouter(
            config=self.config,
            zero_expert_num=self.zero_expert_num,
            rounter_params_dtype=self.rounter_params_dtype,
            prefix=add_prefix("router", prefix),
        )

        self.topk = TopK(
            top_k=self.top_k,
            renormalize=False,
            use_grouped_topk=False,
            correction_bias=self.router.e_score_correction_bias.data,
            layer_id=layer_id,
        )
        self.topk.forward = self.topk.forward_native

        if self.fixed_moe_routing:
            self.register_buffer(
                "local_expert_ids",
                torch.arange(
                    self.num_experts, device=self.router.classifier.weight.device,
                    dtype=torch.int32,
                ),
                persistent=False,
            )

        if getattr(config, "longcat_moe_mxfp4", False):
            if not self.fixed_moe_routing or quant_config is None:
                raise ValueError("LongCat MXFP4 requires fixed NPU expert routing and FP8 weights")
            quant_config = copy(quant_config)
            quant_config.longcat_moe_mxfp4 = True
        self.experts = get_moe_impl_class(quant_config)(
            num_experts=self.num_experts,
            top_k=self.num_experts if self.fixed_moe_routing else self.top_k,
            layer_id=self.layer_id,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
        )
        self.fused_reference_topk = getattr(config, "longcat_npu_fused_reference_topk", False)
        if self.fused_reference_topk and not (_is_npu and self.fixed_moe_routing):
            raise ValueError("LongCat fused top-k requires fixed NPU expert routing")
        if getattr(config, "fixed_moe_static_groups", False):
            if not (_is_npu and self.fixed_moe_routing and get_moe_a2a_backend().is_none()):
                raise ValueError("LongCat fixed MoE groups require local NPU expert routing")
            # Decode and verification send every row to every retained expert.
            # Small batches can reuse the cumulative group ends across replays.
            rows = torch.arange(65, dtype=torch.int64, device=self.local_expert_ids.device)
            experts = torch.arange(1, self.num_experts + 1, dtype=torch.int64, device=rows.device)
            self.experts.register_buffer(
                "_ascend_fixed_group_ends", rows[:, None] * experts, persistent=False
            )
        if getattr(config, "longcat_npu_fixed_mxfp8_routing", False):
            if not hasattr(self.experts, "_ascend_fixed_group_ends"):
                raise ValueError("LongCat fixed MXFP8 routing requires static expert groups")
            group_ends = self.experts._ascend_fixed_group_ends
            columns = torch.arange(
                (group_ends.shape[0] - 1) * self.num_experts,
                device=self.local_expert_ids.device,
                dtype=torch.int32,
            )
            counts = torch.arange(group_ends.shape[0], device=columns.device, dtype=torch.int32)
            reverse = columns // self.num_experts + counts[:, None] * (columns % self.num_experts)
            self.experts.register_buffer("_ascend_fixed_group_reverse", reverse, persistent=False)
        self.fixed_router_stream = None
        if getattr(config, "longcat_npu_parallel_fixed_router", False):
            if not (
                _is_npu
                and self.fixed_moe_routing
                and getattr(config, "parallel_moe_decode", False)
                and isinstance(self.experts, FusedMoE)
                and self.experts.moe_ep_size == self.experts.moe_tp_size == 1
                and not getattr(self.experts, "_dwdp_bound", False)
                and get_moe_a2a_backend().is_none()
                and hasattr(self.experts.quant_method, "project_local_experts")
            ):
                raise ValueError("LongCat parallel fixed routing requires local NPU expert projection")
            self.fixed_router_stream = get_stream("longcat_fixed_router")
        self.topk.bind_runner_backend(self.experts.runner_backend)
        self.use_mc2_copy_experts = (
            _is_npu
            and self.zero_expert_type == "identity"
            and self.zero_expert_num > 0
            and get_moe_a2a_backend().is_ascend_ops()
        )
        # Identity outputs have already been accumulated before local dispatch.
        # A negative ID excludes their zero-weight rows from the MXFP8 GMM.
        self.skip_identity_gmm = (
            _is_npu
            and getattr(config, "longcat_npu_skip_identity_gmm", False)
            and not self.fixed_moe_routing
            and self.zero_expert_type == "identity"
            and 0 < self.zero_expert_num < self.top_k
            and get_moe_a2a_backend().is_none()
            and isinstance(self.experts, FusedMoE)
            and self.experts.moe_ep_size == self.experts.moe_tp_size == 1
            and not getattr(self.experts, "_dwdp_bound", False)
            and getattr(self.experts.quant_method, "requant_block_fp8", False)
        )
        if self.use_mc2_copy_experts:
            self.experts.dispatcher.enable_mc2_copy_experts(self.zero_expert_num)

    def _fixed_router_weights(self, hidden_states, use_split_router, router_observer):
        if self.reference_router_weight is None:
            router_logits = self.router(hidden_states)
            weights = router_logits.softmax(dim=-1) * self.routed_scaling_factor
            routed_weights = weights[:, : self.num_experts].contiguous()
            identity_weight = weights[:, self.num_experts :].sum(
                dim=-1, keepdim=True
            )
        else:
            # Preserve the compute and identity scale of the original
            # top-k separately while evaluating only the retained experts.
            if use_split_router and self.reference_router_high is not None:
                router_logits = torch.ops.longcat_router_probe.forward(
                    hidden_states, self.reference_router_high, self.reference_router_low
                )
            else:
                router_logits = torch.nn.functional.linear(
                    hidden_states.to(self.reference_router_weight.dtype),
                    self.reference_router_weight,
                )
            if self.fused_reference_topk:
                selected_scores, selected, _ = torch.ops.npu.npu_moe_gating_top_k(
                    router_logits,
                    k=self.top_k,
                    bias=self.reference_router_bias,
                    norm_type=0,
                    renorm=0,
                    routed_scaling_factor=float(self.routed_scaling_factor),
                )
            else:
                scores = router_logits.softmax(dim=-1)
                selected = (scores + self.reference_router_bias).topk(
                    self.top_k, dim=-1, sorted=False
                ).indices
                selected_scores = scores.gather(1, selected) * self.routed_scaling_factor
            if router_observer is not None:
                router_observer(self.layer_id, selected, selected_scores)
            is_identity = selected >= self.reference_num_experts
            identity_weight = selected_scores.masked_fill(~is_identity, 0).sum(
                dim=-1, keepdim=True
            )
            compute_weight = selected_scores.masked_fill(is_identity, 0).sum(
                dim=-1, keepdim=True
            )
            if self.reference_compute_ids is None:
                retained_logits = router_logits[:, : self.num_experts]
            else:
                retained_logits = router_logits.index_select(1, self.reference_compute_ids)
            routed_weights = retained_logits.softmax(dim=-1) * compute_weight
        identity_output = (hidden_states * identity_weight).to(hidden_states.dtype)
        return routed_weights, identity_output, router_logits

    def _forward_with_parallel_router(self, hidden_states):
        from sglang.srt.hardware_backend.npu.moe.routing import npu_moe_finalize_routing

        current_stream = torch.npu.current_stream()
        router_stream = self.fixed_router_stream
        router_stream.wait_stream(current_stream)
        hidden_states.record_stream(router_stream)
        with torch.npu.stream(router_stream):
            weights, identity_output, _ = self._fixed_router_weights(hidden_states, True, None)
            weights = weights.to(hidden_states.dtype)
        expert_ids = self.local_expert_ids.expand(hidden_states.shape[0], -1).contiguous()
        expert_output, expanded_rows = self.experts.quant_method.project_local_experts(
            self.experts, hidden_states, expert_ids
        )
        current_stream.wait_stream(router_stream)
        weights.record_stream(current_stream)
        identity_output.record_stream(current_stream)
        contribution = npu_moe_finalize_routing(
            expert_output, expanded_rows, topk_weights=weights, topk_ids=expert_ids
        )
        return contribution, identity_output

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        use_split_router: bool = False,
        router_observer: Optional[Callable] = None,
    ) -> torch.Tensor | Tuple[torch.Tensor, Optional[torch.Tensor]]:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        zero_expert_result = None

        # router_logits: (num_tokens, n_experts)
        if self.fixed_moe_routing and num_tokens == 0:
            return hidden_states, None
        if self.fixed_moe_routing:
            if (
                self.fixed_router_stream is not None
                and use_split_router
                and router_observer is None
            ):
                return self._forward_with_parallel_router(hidden_states)
            routed_weights, identity_output, router_logits = self._fixed_router_weights(
                hidden_states, use_split_router, router_observer
            )
            routing = StandardTopKOutput(
                routed_weights,
                self.local_expert_ids.expand(num_tokens, -1).contiguous(),
                router_logits,
            )
            return self.experts(hidden_states, routing), identity_output
        router_logits = self.router(hidden_states)
        topk_weights, topk_idx, _ = self.topk(
            hidden_states,
            router_logits,
        )
        if _is_npu:
            topk_weights = topk_weights * self.routed_scaling_factor
        # MC2 combine consumes the original identity IDs and weights. Prefill
        # and the other backends add their weighted identity on the source rank.
        if (
            self.zero_expert_type is not None
            and num_tokens > 0
            and (not self.use_mc2_copy_experts or get_is_extend_in_batch())
        ):
            zero_expert_kwargs = (
                {
                    "identity_mask_value": (
                        -1
                        if get_moe_a2a_backend().is_deepep()
                        or (self.skip_identity_gmm and num_tokens <= 64)
                        else 0
                    )
                }
                if _is_npu
                else {}
            )
            zero_expert_result = zero_experts_compute_triton(
                expert_indices=topk_idx,
                expert_scales=topk_weights,
                num_experts=self.num_experts,
                zero_expert_type=self.zero_expert_type,
                hidden_states=hidden_states,
                **zero_expert_kwargs,
            )
        topk_output = StandardTopKOutput(topk_weights, topk_idx, _)

        final_hidden_states = self.experts(hidden_states, topk_output)

        if _is_npu:
            return final_hidden_states.view(num_tokens, hidden_dim), zero_expert_result

        final_hidden_states *= self.routed_scaling_factor
        if zero_expert_result is not None:
            final_hidden_states += zero_expert_result.to(final_hidden_states.device)

        return final_hidden_states.view(num_tokens, hidden_dim)

    def get_moe_weights(self):
        return [
            x.data
            for name, x in self.experts.named_parameters()
            if name not in ["correction_bias"]
            and filter_moe_weight_param_global_expert(
                name, x, self.experts.num_local_experts
            )
        ]


class LongcatFlashDecoderLayer(nn.Module):
    def __init__(
        self,
        config: LongcatFlashConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_id = layer_id
        self.alt_stream = alt_stream
        self.self_attn = nn.ModuleList(
            [
                DeepseekV2AttentionMLA(
                    config=config,
                    hidden_size=config.hidden_size,
                    num_heads=config.num_attention_heads,
                    qk_nope_head_dim=config.qk_nope_head_dim,
                    qk_rope_head_dim=config.qk_rope_head_dim,
                    v_head_dim=config.v_head_dim,
                    q_lora_rank=config.q_lora_rank,
                    kv_lora_rank=config.kv_lora_rank,
                    rope_theta=(
                        config.rope_parameters["rope_theta"]
                        if "rope_theta" in getattr(config, "rope_parameters", {})
                        else config.rope_theta
                    ),
                    rope_scaling=getattr(config, "rope_scaling", None),
                    max_position_embeddings=config.max_position_embeddings,
                    quant_config=(
                        None
                        if "self_attn" in getattr(config, "disable_quant_module", [])
                        else quant_config
                    ),
                    layer_id=layer_id * 2 + i,
                    reduce_results=False,
                    prefix=add_prefix(f"self_attn.{i}", prefix),
                    alt_stream=self.alt_stream,
                )
                for i in range(2)
            ]
        )

        self.input_layernorm = nn.ModuleList(
            [RMSNorm(config.hidden_size, eps=config.rms_norm_eps) for i in range(2)]
        )
        self.post_attention_layernorm = nn.ModuleList(
            [RMSNorm(config.hidden_size, eps=config.rms_norm_eps) for i in range(2)]
        )

        self.mlps = nn.ModuleList(
            [
                LongcatFlashMLP(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    hidden_act=config.hidden_act,
                    quant_config=(
                        None
                        if "mlps" in getattr(config, "disable_quant_module", [])
                        else quant_config
                    ),
                    reduce_results=False,
                    prefix=add_prefix(f"mlps.{i}", prefix),
                    npu_prepack_weights=getattr(config, "longcat_npu_prepack_weights", False),
                    npu_down_proj_nz=getattr(config, "longcat_npu_down_proj_nz", False),
                )
                for i in range(2)
            ]
        )

        if get_parallel().moe_dense_tp_size == 1 and any(
            mlp.gate_up_proj.output_size_per_partition != 2 * config.intermediate_size
            or mlp.down_proj.input_size_per_partition != config.intermediate_size
            for mlp in self.mlps
        ):
            raise RuntimeError("LongCat local FFN requires full gate/up and down weights on each rank")

        self.mlp = LongcatFlashMoE(
            layer_id=self.layer_id,
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
        )

        self.moe_decode_stream = None
        if getattr(config, "parallel_moe_decode", False):
            if not _is_npu:
                raise ValueError("Concurrent LongCat MoE decode requires an NPU")
            self.moe_decode_stream = get_stream("longcat_moe_decode")
            cube_limit = getattr(config, "longcat_npu_moe_stream_cube_limit", None)
            if cube_limit is not None:
                if not isinstance(cube_limit, int) or cube_limit <= 0:
                    raise ValueError("LongCat MoE stream limits require a positive NPU cube count")
                torch.npu.set_stream_limit(self.moe_decode_stream, cube_limit, 2 * cube_limit)

        self.fuse_mla_mxfp8 = getattr(config, "longcat_npu_fuse_mla_mxfp8", False)
        if self.fuse_mla_mxfp8:
            from sglang.srt.hardware_backend.npu.attention.mla_preprocess import (
                is_mla_preprocess_enabled,
            )

            if not (
                _is_npu and get_parallel().attn_tp_size == 1 and is_mla_preprocess_enabled()
            ):
                raise ValueError("LongCat fused MLA quantization requires local NPU MLAProlog")

        self.fuse_ffn_mxfp8 = getattr(config, "longcat_npu_fuse_ffn_mxfp8", False)
        if self.fuse_ffn_mxfp8:
            from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                npu_w8a8_mxfp8_linear,
            )

            if not (
                _is_npu
                and get_parallel().moe_dense_tp_size == 1
                and all(
                    getattr(linear.quant_method, "w8a8_block_fp8_linear", None)
                    is npu_w8a8_mxfp8_linear
                    for mlp in self.mlps
                    for linear in (mlp.gate_up_proj, mlp.down_proj)
                )
            ):
                raise ValueError("LongCat fused FFN quantization requires local NPU MXFP8 FFNs")
        second_ffn_read = NORM_QUANT_READOUT if self.fuse_ffn_mxfp8 else NORM_READOUT
        self.attn_boundary, self.moe_boundary = append_stages(
            (
                declare_attn(),
                self.input_layernorm[0],
                {"qkv_latent_func": self.self_attn[0].prepare_qkv_latent},
            ),
            (
                declare_ffn(sparse=True, next_layer_sparse=True),
                self.post_attention_layernorm[0],
            ),
        )
        self.first_ffn_boundary, self.second_attn_boundary, self.second_ffn_boundary = (
            append_stages(
                (
                    declare_ffn(),
                    self.post_attention_layernorm[0],
                ),
                (
                    declare_attn(),
                    self.input_layernorm[1],
                    {"qkv_latent_func": self.self_attn[1].prepare_qkv_latent},
                ),
                (
                    declare_ffn(read=second_ffn_read),
                    self.post_attention_layernorm[1],
                ),
                prepared_from=self.moe_boundary.declaration,
            )
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator: BumpAllocator,
        prev_topk_indices: Optional[torch.Tensor],
        router_observer: Optional[Callable] = None,
    ) -> torch.Tensor:
        # first_attn
        hidden_states = self._prepare_attention(
            self.attn_boundary, self.self_attn[0], hidden_states,
            forward_batch, prev_topk_indices,
        )
        if isinstance(hidden_states, tuple) or hidden_states.shape[0] != 0:
            attn_out = self.self_attn[0](
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                prev_topk_indices=prev_topk_indices,
            )
            if isinstance(attn_out, tuple):
                hidden_states, prev_topk_indices = attn_out
            else:
                hidden_states = attn_out

        # moe
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.moe_boundary.prepare(hidden_states, forward_batch)
        moe_input = hidden_states.clone()
        moe_stream = self.moe_decode_stream
        # Idle ranks must issue the same collectives in the same order as their
        # peers. Keep the serial order across the group when any rank prefills.
        parallel_moe = (
            moe_stream is not None
            and not get_is_extend_in_batch()
            and (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
            )
        )
        if parallel_moe:
            main_stream = torch.npu.current_stream()
            moe_stream.wait_stream(main_stream)
            moe_input.record_stream(moe_stream)
            with torch.npu.stream(moe_stream):
                # Dynamic routing must finish Top-K before dispatch on this stream.
                # Only fixed routing can overlap the router with expert projection.
                moe_output = self.mlp(
                    moe_input,
                    use_split_router=self.mlp.fixed_moe_routing,
                    router_observer=router_observer,
                )
        else:
            moe_output = self.mlp(moe_input, router_observer=router_observer)
            moe_hidden_states = self._finish_moe_branch(moe_output, forward_batch)

        hidden_states, prev_topk_indices = self.forward_mlp(
            hidden_states,
            positions,
            forward_batch,
            zero_allocator,
            prev_topk_indices,
        )
        if parallel_moe:
            main_stream.wait_stream(moe_stream)
            for contribution in moe_output:
                if contribution is not None:
                    contribution.record_stream(main_stream)
            moe_hidden_states = self._finish_moe_branch(moe_output, forward_batch)

        hidden_states = self.moe_boundary.merge_branch(
            moe_hidden_states,
            hidden_states,
            self.second_ffn_boundary,
            forward_batch,
        )
        return hidden_states, prev_topk_indices

    def _prepare_attention(
        self, boundary, attention, hidden_states, forward_batch, prev_topk_indices
    ):
        quant_format = ""
        if (
            self.fuse_mla_mxfp8
            and forward_batch.forward_mode.is_target_verify()
            and attention.skip_topk
            and prev_topk_indices is not None
            and boundary.reads_quantized(forward_batch)
        ):
            # This attention reuses sparse indices, so only MLAProlog reads the norm.
            quant_format = "npu_mxfp8"
        return boundary.prepare(hidden_states, forward_batch, quant_format=quant_format)

    def _finish_moe_branch(self, moe_output, forward_batch):
        if _is_npu:
            moe_output, identity_output = moe_output
        contribution = self.moe_boundary.branch_output(moe_output, forward_batch)
        if _is_npu and identity_output is not None:
            # Add identity after the expert sum, on the same output token rows.
            rows, _, to = self.moe_boundary.plan.branch_rows(forward_batch)
            contribution += move_rows(identity_output, rows, to, forward_batch)
        return contribution

    def forward_mlp(
        self,
        hidden_states,
        positions,
        forward_batch,
        zero_allocator,
        prev_topk_indices,
    ):
        fuse_ffn_mxfp8 = self.fuse_ffn_mxfp8 and (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        )
        # first_mlp, on the input the MoE's boundary read
        hidden_states = self.first_ffn_boundary.branch_input(
            self.moe_boundary, hidden_states, forward_batch
        )
        hidden_states = self.mlps[0](
            hidden_states, fuse_swiglu_mxfp8=fuse_ffn_mxfp8
        )
        hidden_states = self.first_ffn_boundary.finish(hidden_states, forward_batch)

        # second_attn_boundary
        hidden_states = self._prepare_attention(
            self.second_attn_boundary, self.self_attn[1], hidden_states,
            forward_batch, prev_topk_indices,
        )
        if isinstance(hidden_states, tuple) or hidden_states.shape[0] != 0:
            attn_out = self.self_attn[1](
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                prev_topk_indices=prev_topk_indices,
            )
            if isinstance(attn_out, tuple):
                hidden_states, prev_topk_indices = attn_out
            else:
                hidden_states = attn_out

        # second_mlp
        hidden_states = self.second_attn_boundary.finish(hidden_states, forward_batch)
        quant_format = (
            "npu_mxfp8"
            if fuse_ffn_mxfp8 and self.second_ffn_boundary.reads_quantized(forward_batch)
            else ""
        )
        hidden_states = self.second_ffn_boundary.prepare(
            hidden_states, forward_batch, quant_format=quant_format
        )
        hidden_states = self.mlps[1](
            hidden_states, fuse_swiglu_mxfp8=fuse_ffn_mxfp8
        )
        hidden_states = self.second_ffn_boundary.finish(hidden_states, forward_batch)

        return hidden_states, prev_topk_indices


def _load_longcat_lsa_library(setting, filename: str) -> None:
    if setting is True:
        import sgl_kernel_npu

        library = Path(sgl_kernel_npu.__file__).resolve().parent / "lib" / filename
        if not library.is_file():
            raise FileNotFoundError(
                f"{filename} is missing from the installed sgl-kernel-npu wheel. "
                "Install an Ascend 950 wheel built with SGL_KERNEL_NPU_ENABLE_LONGCAT2=1."
            )
        setting = str(library)
    torch.ops.load_library(setting)


class LongcatFlashModel(nn.Module):
    fall_back_to_pt_during_load = False

    def __init__(
        self,
        config: LongcatFlashConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.vocab_size = config.vocab_size

        if config.use_ngram_embedding:
            self.use_ngram_embedding = True
            self.embed_tokens = NgramEmbedding(
                num_embeddings=config.vocab_size,
                embedding_dim=config.hidden_size,
                over_embedding_m=config.ngram_embedding_m,
                over_embedding_k=config.ngram_embedding_k,
                over_embedding_n=config.ngram_embedding_n,
                eos_token_id=config.eos_token_id,
                shard_oe_across_dp=getattr(config, "shard_oe_across_dp", False),
                host_mapped_oe=getattr(config, "host_mapped_oe", False),
                shared_host_oe=getattr(config, "shared_host_oe", False),
            )
        else:
            self.use_ngram_embedding = False
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                use_attn_tp_group=is_dp_attention_enabled(),
            )

        self.alt_stream = (
            get_stream("alt")
            if not _is_npu or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
            else None
        )
        with layer_stack():
            self.layers = nn.ModuleList(
                [
                    LongcatFlashDecoderLayer(
                        config,
                        layer_id,
                        quant_config=quant_config,
                        prefix=add_prefix(f"layers.{layer_id}", prefix),
                        alt_stream=self.alt_stream,
                    )
                    for layer_id in range(config.num_hidden_layers)
                ]
            )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers_to_capture = []
        self.reuse_npu_mla_inputs = _is_npu and getattr(
            config, "longcat_npu_reuse_mla_inputs", False
        )
        self.npu_lsa_v2_diagnostics = getattr(config, "longcat_npu_lsa_v2_diagnostics", False)
        self.npu_lsa_v2_sort_scores = None
        exact_lsa_library = getattr(config, "longcat_npu_lsa_v2_exact_library", None)
        self.npu_lsa_v2_exact_topk = 0
        self.npu_lsa_v2_exact_restore = False
        self.npu_lsa_v2_device_metadata = False
        self.npu_lsa_v2_rescore = getattr(config, "longcat_npu_lsa_v2_rescore", False)
        self.npu_lsa_canonical_order = getattr(config, "longcat_npu_lsa_canonical_order", False)
        lsa_v2_library = getattr(config, "longcat_npu_lsa_v2_library", None)
        if lsa_v2_library:
            if not (_is_npu and self.reuse_npu_mla_inputs and get_parallel().attn_tp_size == 1):
                raise ValueError("LongCat Lightning Indexer V2 requires local NPU MLA verify metadata")
            _load_longcat_lsa_library(lsa_v2_library, "liblongcat_qli_v2_probe.so")
            self.npu_lsa_v2_sort_scores = getattr(config, "longcat_npu_lsa_v2_sort_scores", False)
        if exact_lsa_library:
            if not (lsa_v2_library and self.npu_lsa_v2_sort_scores and not self.npu_lsa_v2_rescore):
                raise ValueError("Exact LongCat LSA requires V2 metadata and score sorting")
            self.npu_lsa_v2_exact_topk = getattr(config, "longcat_npu_lsa_v2_exact_topk", 1024)
            if self.npu_lsa_v2_exact_topk not in (1024, 1536):
                raise ValueError("Exact LongCat LSA requires a 1024 or 1536 shortlist")
            _load_longcat_lsa_library(exact_lsa_library, "liblongcat_lsa_v2_exact.so")
            self.npu_lsa_v2_device_metadata = getattr(config, "longcat_npu_lsa_v2_device_metadata", False)
            self.npu_lsa_v2_exact_restore = getattr(config, "longcat_npu_lsa_v2_exact_restore", False)
            if self.npu_lsa_v2_exact_restore and self.npu_lsa_v2_exact_topk != 1024:
                raise ValueError("LongCat LSA fused restore requires 1024 history candidates")
        self.exact_lsa_decode = getattr(config, "longcat_npu_exact_lsa_decode", False)
        if self.exact_lsa_decode and not (
            self.npu_lsa_v2_exact_restore and self.npu_lsa_v2_device_metadata
        ):
            raise ValueError(
                "LongCat decode requires Exact LSA with device metadata and fused restore"
            )
        calibration_dir = getattr(config, "longcat_router_calibration_dir", None)
        self.router_calibration_dir = Path(calibration_dir) if calibration_dir else None
        self.router_calibration = {}

    def _record_selected_router(self, layer_id, selected, scores):
        experts = selected.cpu().flatten().to(torch.int64)
        contribution = torch.bincount(
            experts, weights=scores.cpu().flatten().to(torch.float64), minlength=896
        )
        total = self.router_calibration.get(layer_id)
        self.router_calibration[layer_id] = contribution if total is None else total + contribution

    def _save_router_calibration(self):
        rank = get_parallel().attn_dp_rank
        result = self.router_calibration_dir / f"rank-{rank}.json"
        temporary = result.with_suffix(".tmp")
        temporary.write_text(json.dumps({
            layer_id: counts.tolist() for layer_id, counts in self.router_calibration.items()
        }))
        temporary.replace(result)

    def get_input_embeddings(self) -> torch.Tensor:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
    ) -> torch.Tensor:
        total_num_layers = len(self.layers)
        device = input_embeds.device if input_embeds is not None else input_ids.device
        zero_allocator = BumpAllocator(
            buffer_size=total_num_layers * 2 * (2 if forward_batch.can_run_tbo else 1),
            dtype=torch.float32,
            device=device,
        )
        if input_embeds is None:
            if self.use_ngram_embedding:
                hidden_states = self.embed_tokens(input_ids, forward_batch)
            else:
                hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = input_embeds

        residual_batch.start(forward_batch)

        aux_hidden_states = []
        topk_indices = None
        calibrating = (
            self.router_calibration_dir is not None
            and forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_draft_extend_v2()
            and (self.router_calibration_dir / "enable").is_file()
        )
        router_observer = self._record_selected_router if calibrating else None
        mla_inputs = (
            {
                "lsa_v2_sort_scores": self.npu_lsa_v2_sort_scores,
                "lsa_v2_rescore": self.npu_lsa_v2_rescore,
                "lsa_v2_exact_topk": self.npu_lsa_v2_exact_topk,
                "lsa_v2_exact_restore": self.npu_lsa_v2_exact_restore,
                "lsa_v2_device_metadata": self.npu_lsa_v2_device_metadata,
                "lsa_v2_diagnostics": self.npu_lsa_v2_diagnostics,
                "lsa_canonical_order": self.npu_lsa_canonical_order,
            }
            if self.reuse_npu_mla_inputs
            and (
                forward_batch.forward_mode.is_target_verify()
                or (
                    self.exact_lsa_decode
                    and forward_batch.forward_mode.is_decode()
                    and 0 < forward_batch.batch_size <= 4
                    and hidden_states.shape[0] == forward_batch.batch_size
                )
            )
            else None
        )
        with get_forward().scoped(npu_mla_forward_inputs=mla_inputs):
            for i in range(total_num_layers):
                if i in self.layers_to_capture:
                    aux_hidden_states.append(
                        residual_batch.snapshot(hidden_states, forward_batch)
                    )
                with get_global_expert_distribution_recorder().with_current_layer(i):
                    layer = self.layers[i]
                    hidden_states, topk_indices = layer(
                        positions,
                        hidden_states,
                        forward_batch,
                        zero_allocator,
                        topk_indices,
                        router_observer,
                    )

        if calibrating and self.router_calibration:
            self._save_router_calibration()

        hidden_states = residual_batch.final_norm(
            hidden_states, forward_batch, self.norm, skip_empty=True
        )

        if len(aux_hidden_states) == 0:
            return hidden_states

        return hidden_states, aux_hidden_states


class LongcatFlashForCausalLM(nn.Module):
    # for quark model load
    packed_modules_mapping = {}

    def __init__(
        self,
        config: LongcatFlashConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()

        # for quark model load
        # Fuse q_a_proj and kv_a_proj_with_mqa along output dimension when q_lora_rank is not None
        self.fuse_qkv_a_proj = (
            hasattr(config, "q_lora_rank") and config.q_lora_rank is not None
        )
        if self.fuse_qkv_a_proj:
            self.packed_modules_mapping["fused_qkv_a_proj_with_mqa"] = [
                "q_a_proj",
                "kv_a_proj_with_mqa",
            ]

        self.config = config
        self.quant_config = quant_config
        self.model = LongcatFlashModel(
            config, quant_config, prefix=add_prefix("model", prefix)
        )
        self.use_ngram_embedding = config.use_ngram_embedding
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        self.logits_processor = LogitsProcessor(config)
        self.capture_aux_hidden_states = False

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
    ) -> torch.Tensor:
        hidden_states = self.model(input_ids, positions, forward_batch, input_embeds)

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )

    def post_load_weights(self, weight_names=None):
        # Perform post-processing after loading weights
        if weight_names is None:
            layer_ids = range(self.config.num_hidden_layers)
        else:
            layer_ids = set()
            for name in weight_names:
                if "kv_b_proj" in name:
                    layer_id = int(name.split(".")[2])
                    if layer_id < self.config.num_hidden_layers:
                        layer_ids.add(layer_id)

        for layer_id in layer_ids:
            for i in range(2):
                self_attn = self.model.layers[layer_id].self_attn[i]
                if hasattr(self_attn.kv_b_proj, "qweight"):
                    # AWQ compatible
                    if _is_cuda or _is_hip:
                        w = awq_dequantize(
                            self_attn.kv_b_proj.qweight,
                            self_attn.kv_b_proj.scales,
                            self_attn.kv_b_proj.qzeros,
                        ).T
                    else:
                        w = awq_dequantize(
                            self_attn.kv_b_proj.qweight,
                            self_attn.kv_b_proj.scales,
                            self_attn.kv_b_proj.qzeros,
                            0,
                            0,
                            0,
                        ).T
                else:
                    w = self_attn.kv_b_proj.weight
                use_deep_gemm_bmm = False

                if w.dtype in (
                    torch.float8_e4m3fn,
                    torch.float8_e4m3fnuz,
                ):
                    if (
                        hasattr(self.quant_config, "weight_block_size")
                        and self.quant_config.weight_block_size is not None
                    ):
                        weight_block_size = self.quant_config.weight_block_size
                        assert hasattr(self_attn.kv_b_proj, "weight_scale_inv")
                        if _is_fp8_fnuz:
                            weight, weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                                weight=w,
                                weight_scale=self_attn.kv_b_proj.weight_scale_inv,
                                input_scale=None,
                            )
                        else:
                            weight = w
                            weight_scale = self_attn.kv_b_proj.weight_scale_inv

                        if (
                            _is_cuda
                            and weight_block_size[0] == 128
                            and weight_block_size[1] == 128
                        ):
                            if (
                                deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
                                and current_arch().is_sm(9)
                                and envs.SGLANG_USE_DEEPGEMM_BMM.get()
                            ):
                                block_scale = weight_scale
                                use_deep_gemm_bmm = True
                            else:
                                w = block_quant_dequant(
                                    weight,
                                    weight_scale,
                                    weight_block_size,
                                    torch.bfloat16,
                                )
                        elif _is_npu:
                            # NPU MLA BMMs consume unscaled BF16 weights. Dequantize
                            # the derived weights without a tensor-FP8 round trip;
                            # kv_b_proj itself retains its block-FP8 parameters.
                            w = block_quant_dequant(
                                weight,
                                weight_scale,
                                weight_block_size,
                                torch.bfloat16,
                            )
                        else:
                            w, scale = block_quant_to_tensor_quant(
                                weight, weight_scale, weight_block_size
                            )
                            self_attn.w_scale = scale
                    else:
                        if _is_fp8_fnuz:
                            weight, weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                                weight=w,
                                weight_scale=self_attn.kv_b_proj.weight_scale,
                                input_scale=None,
                            )
                        else:
                            weight = w
                            weight_scale = self_attn.kv_b_proj.weight_scale

                        w, scale = channel_quant_to_tensor_quant(weight, weight_scale)
                        self_attn.w_scale = scale

                if w.dtype == torch.int8:
                    if hasattr(self.quant_config, "weight_block_size"):
                        # block-wise int8 need it
                        weight_block_size = self.quant_config.weight_block_size
                        if weight_block_size is not None:
                            assert hasattr(self_attn.kv_b_proj, "weight_scale_inv")
                            weight = w
                            weight_scale = self_attn.kv_b_proj.weight_scale_inv
                            w = int8_block_dequant(
                                weight, weight_scale, weight_block_size
                            ).to(torch.bfloat16)
                    else:
                        # channel-wise int8 need it
                        w = w.to(torch.bfloat16) * self_attn.kv_b_proj.weight_scale.to(
                            torch.bfloat16
                        )

                w_kc, w_vc = w.unflatten(
                    0, (-1, self_attn.qk_nope_head_dim + self_attn.v_head_dim)
                ).split([self_attn.qk_nope_head_dim, self_attn.v_head_dim], dim=1)
                if not use_deep_gemm_bmm:
                    self_attn.w_kc = bind_or_assign(
                        self_attn.w_kc,
                        w_kc.transpose(1, 2).contiguous().transpose(1, 2),
                    )
                    if _is_npu and getattr(self.config, "longcat_npu_prepack_weights", False):
                        # CANN can read this value projection directly without a per-step transpose.
                        w_vc = w_vc.transpose(1, 2).contiguous()
                    else:
                        w_vc = w_vc.contiguous().transpose(1, 2)
                    self_attn.w_vc = bind_or_assign(self_attn.w_vc, w_vc)
                    if (
                        hasattr(self_attn.kv_b_proj, "weight_scale")
                        and self_attn.w_scale is None
                    ):
                        self_attn.w_scale = bind_or_assign(
                            self_attn.w_scale, self_attn.kv_b_proj.weight_scale
                        )
                        if _is_hip:
                            self_attn.w_scale *= 2.0
                else:
                    num_tiles_k = self_attn.qk_nope_head_dim // weight_block_size[1]
                    num_tiles_n = self_attn.v_head_dim // weight_block_size[0]
                    ws_kc, ws_vc = block_scale.unflatten(
                        0, (-1, (num_tiles_k + num_tiles_n))
                    ).split([num_tiles_k, num_tiles_n], dim=1)
                    self_attn.w_scale_k = bind_or_assign(
                        self_attn.w_scale_k, ws_kc.transpose(1, 2).contiguous()
                    )
                    self_attn.w_scale_v = bind_or_assign(
                        self_attn.w_scale_v, ws_vc.contiguous()
                    )
                    self_attn.w_kc = bind_or_assign(
                        self_attn.w_kc, w_kc.transpose(1, 2).contiguous()
                    )
                    self_attn.w_vc = bind_or_assign(self_attn.w_vc, w_vc.contiguous())
                    self_attn.use_deep_gemm_bmm = True

                if self.config.mla_scale_q_lora:
                    self_attn.q_a_layernorm.weight.data *= (
                        self.config.hidden_size / self.config.q_lora_rank
                    ) ** 0.5
                if self.config.mla_scale_kv_lora:
                    self_attn.kv_a_layernorm.weight.data *= (
                        self.config.hidden_size / self.config.kv_lora_rank
                    ) ** 0.5

        # TODO(linguoyuan) EPMoE not support DEEPGEMM_BLACKWELL, DeepEP needs to be supported in the future
        deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0 = False

        if should_deepgemm_weight_requant_ue8m0(
            weight_block_size=getattr(self.quant_config, "weight_block_size", None)
        ):
            self._weight_requant_ue8m0()

    def _weight_requant_ue8m0(self):
        weight_block_size = self.quant_config.weight_block_size

        for layer_id in range(self.config.num_hidden_layers):
            layer = self.model.layers[layer_id]
            for i in range(2):
                self_attn = layer.self_attn[i]
                module_list = [
                    self_attn.kv_b_proj,
                    self_attn.o_proj,
                ]

                if self.config.q_lora_rank is not None:
                    module_list.append(self_attn.fused_qkv_a_proj_with_mqa)
                    module_list.append(self_attn.q_b_proj)
                else:
                    module_list.append(self_attn.kv_a_proj_with_mqa)
                    module_list.append(self_attn.q_proj)

                for module in module_list:
                    if hasattr(module, "weight_scale_inv"):
                        requant_weight_ue8m0_inplace(
                            module.weight, module.weight_scale_inv, weight_block_size
                        )

                mlp = layer.mlps[i]
                assert isinstance(mlp, LongcatFlashMLP)
                for module in [
                    mlp.gate_up_proj,
                    mlp.down_proj,
                ]:
                    if hasattr(module, "weight_scale_inv"):
                        requant_weight_ue8m0_inplace(
                            module.weight, module.weight_scale_inv, weight_block_size
                        )

        for layer_id in range(self.config.num_hidden_layers):
            experts = layer.mlp.experts
            if isinstance(experts, DeepEPMoE):
                for w in [
                    (experts.w13_weight, experts.w13_weight_scale_inv),
                    (experts.w2_weight, experts.w2_weight_scale_inv),
                ]:
                    requant_weight_ue8m0_inplace(w[0], w[1], weight_block_size)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        self.reference_compute_selection = self._reference_compute_selection()
        if self.reference_compute_selection is not None:
            weights = self._replace_compute_experts(weights)
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts,
        )

        # Fuse q_a_proj and kv_a_proj_with_mqa along output dimension when q_lora_rank is not None
        fuse_qkv_a_proj = hasattr(self.config, "q_lora_rank") and (
            self.config.q_lora_rank is not None
        )
        cached_a_proj = {} if fuse_qkv_a_proj else None
        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = []
            params_dict = dict(self.named_parameters())
            weight_names = []
            for name, loaded_weight in weights:
                if "mtp" in name:
                    continue
                layer_id = get_layer_id(name)
                if layer_id is not None and layer_id >= self.config.num_hidden_layers:
                    continue
                use_async_loading = should_async_load(loaded_weight)
                if self.use_ngram_embedding:
                    # Original LongCat-2.0 checkpoints number OE branches from zero.
                    name = re.sub(
                        r"^model\.oe_embed_tokens(\d+)\.weight$",
                        r"model.ngram_embeddings.embedders.\1.weight",
                        name,
                    )
                    name = re.sub(
                        r"^model\.oe_embed_proj(\d+)\.weight$",
                        r"model.ngram_embeddings.post_projs.\1.weight",
                        name,
                    )
                    if ".embed_tokens." in name:
                        name = "model.embed_tokens.word_embeder.weight"
                    if ".ngram_embeddings" in name:
                        self.model.embed_tokens.load_weight(None, name, loaded_weight)
                        continue
                weight_names.append(name)
                if "rotary_emb.inv_freq" in name:
                    continue
                for param_name, weight_name, shard_id in stacked_params_mapping:
                    # Skip non-stacked layers and experts (experts handled below).
                    if weight_name not in name:
                        continue
                    # We have mlp.experts[0].gate_proj in the checkpoint.
                    # Since we handle the experts below in expert_params_mapping,
                    # we need to skip here BEFORE we update the name, otherwise
                    # name will be updated to mlp.experts[0].gate_up_proj, which
                    # will then be updated below in expert_params_mapping
                    # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                    if ("mlp.experts." in name) and name not in params_dict:
                        continue
                    name = name.replace(weight_name, param_name)
                    # Skip loading extra bias for GPTQ models.
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    maybe_executor_submit(
                        executor=executor,
                        futures=futures,
                        use_async=use_async_loading,
                        func=weight_loader,
                        func_args=(param, loaded_weight, shard_id),
                    )
                    break
                else:
                    for mapping in expert_params_mapping:
                        param_name, weight_name, expert_id, shard_id = mapping
                        if weight_name not in name:
                            continue
                        name = name.replace(weight_name, param_name)
                        param = params_dict[name]
                        weight_loader = param.weight_loader
                        maybe_executor_submit(
                            executor=executor,
                            futures=futures,
                            use_async=use_async_loading,
                            func=weight_loader,
                            func_args=(param, loaded_weight, name),
                            func_kwargs={
                                "shard_id": shard_id,
                                "expert_id": expert_id,
                            },
                        )
                        break
                    else:
                        # Skip loading extra bias for GPTQ models.
                        if name.endswith(".bias") and name not in params_dict:
                            continue
                        if fuse_qkv_a_proj and (
                            "q_a_proj" in name or "kv_a_proj_with_mqa" in name
                        ):
                            cached_a_proj[name] = loaded_weight
                            q_a_proj_name = (
                                name
                                if "q_a_proj" in name
                                else name.replace("kv_a_proj_with_mqa", "q_a_proj")
                            )
                            kv_a_proj_name = (
                                name
                                if "kv_a_proj_with_mqa" in name
                                else name.replace("q_a_proj", "kv_a_proj_with_mqa")
                            )

                            # When both q_a_proj and kv_a_proj_with_mqa has been cached, load the fused weight to parameter
                            if (
                                q_a_proj_name in cached_a_proj
                                and kv_a_proj_name in cached_a_proj
                            ):
                                q_a_proj_weight = cached_a_proj[q_a_proj_name]
                                kv_a_proj_weight = cached_a_proj[kv_a_proj_name]
                                cat_dim = 0
                                if self.quant_config is not None and (
                                    self.quant_config.get_name() == "awq"
                                    or self.quant_config.get_name() == "awq_marlin"
                                    or self.quant_config.get_name() == "moe_wna16"
                                ):
                                    cat_dim = 1
                                fused_weight = torch.cat(
                                    [q_a_proj_weight, kv_a_proj_weight], dim=cat_dim
                                )
                                param_name = (
                                    name.replace(
                                        "q_a_proj", "fused_qkv_a_proj_with_mqa"
                                    )
                                    if "q_a_proj" in name
                                    else name.replace(
                                        "kv_a_proj_with_mqa",
                                        "fused_qkv_a_proj_with_mqa",
                                    )
                                )
                                param = params_dict[param_name]

                                weight_loader = getattr(
                                    param, "weight_loader", default_weight_loader
                                )
                                maybe_executor_submit(
                                    executor=executor,
                                    futures=futures,
                                    use_async=use_async_loading,
                                    func=weight_loader,
                                    func_args=(param, fused_weight),
                                )
                                cached_a_proj.pop(q_a_proj_name)
                                cached_a_proj.pop(kv_a_proj_name)
                        else:
                            if (
                                "k_scale" in name or "v_scale" in name
                            ) and name not in params_dict:
                                # modelopt attn kv scale is named differently
                                for scale in ["k_scale", "v_scale"]:
                                    if scale in name:
                                        name = name.replace(
                                            f"{scale[0]}_proj", "attn_mqa"
                                        )
                                        break
                            if name not in params_dict:
                                # modelopt ckpt contains not needed weights for MTP module:
                                # model.decoder.self_attn.attn_mqa.v_scale and
                                # model.decoder.self_attn.attn_mqa.k_scale
                                logger.warning(f"{name} not found in params_dict.")
                                continue
                            param = params_dict[name]
                            weight_loader = getattr(
                                param, "weight_loader", default_weight_loader
                            )
                            maybe_executor_submit(
                                executor=executor,
                                futures=futures,
                                use_async=use_async_loading,
                                func=weight_loader,
                                func_args=(param, loaded_weight),
                            )

            # Wait for all tasks to complete and raise any exceptions.
            for future in concurrent.futures.as_completed(futures):
                future.result()

        if self.use_ngram_embedding:
            self.model.embed_tokens.finalize_shared_host_oe()
        self.post_load_weights(weight_names=weight_names)
        reference_path = getattr(self.config, "fixed_moe_reference_router_path", None)
        if reference_path:
            self._load_reference_routers(Path(reference_path))

    def _reference_compute_selection(self):
        manifest = getattr(self.config, "longcat_compute_expert_selection", None)
        if manifest is None:
            return None
        if not (
            getattr(self.config, "fixed_moe_routing", False)
            and getattr(self.config, "fixed_moe_reference_router_path", None)
        ):
            raise ValueError("LongCat reselected experts require the original reference router")
        data = json.loads(Path(manifest).read_bytes())
        selection = {int(layer): ids for layer, ids in data["layers"].items()}
        if sorted(selection) != list(range(self.config.num_hidden_layers)):
            raise ValueError("LongCat expert selection must cover every decoder layer")
        if any(
            len(ids) != self.config.n_routed_experts
            or len(set(ids)) != len(ids)
            or any(not isinstance(i, int) or not 0 <= i < 768 for i in ids)
            for ids in selection.values()
        ):
            raise ValueError("Invalid LongCat compute expert selection")
        return selection

    def _replace_compute_experts(self, weights):
        from safetensors import safe_open

        for name, tensor in weights:
            if ".mlp.experts." not in name:
                yield name, tensor
        source = Path(self.config.fixed_moe_reference_router_path)
        index = json.loads((source / "model.safetensors.index.json").read_bytes())["weight_map"]
        shards = defaultdict(list)
        for layer, selected in self.reference_compute_selection.items():
            for local, original in enumerate(selected):
                for projection in ("gate_proj", "up_proj", "down_proj"):
                    for tensor in ("weight", "weight_scale_inv"):
                        prefix = f"model.layers.{layer}.mlp.experts."
                        suffix = f".{projection}.{tensor}"
                        original_name = f"{prefix}{original}{suffix}"
                        shards[index[original_name]].append((original_name, f"{prefix}{local}{suffix}"))
        for shard, tensors in shards.items():
            with safe_open(source / shard, framework="pt", device="cpu") as checkpoint:
                for original_name, local_name in tensors:
                    yield local_name, checkpoint.get_tensor(original_name)

    def _load_reference_routers(self, path: Path) -> None:
        from safetensors import safe_open

        source = json.loads((path / "config.json").read_text())
        index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        num_experts = source["n_routed_experts"]
        total_experts = num_experts + source["zero_expert_num"]
        if (
            source["moe_topk"] != self.config.moe_topk
            or source.get("router_bias")
            or source["zero_expert_type"] != "identity"
            or num_experts < self.config.n_routed_experts
        ):
            raise ValueError("Incompatible LongCat reference routing configuration")

        split_router_path = getattr(self.config, "longcat_npu_split_router_library", None)
        if split_router_path:
            if not _is_npu or not getattr(self.config, "parallel_moe_decode", False):
                raise ValueError("LongCat split router weights require concurrent NPU MoE")
            torch.ops.load_library(split_router_path)

        for layer_idx, layer in enumerate(self.model.layers):
            router = layer.mlp
            prefix = f"model.layers.{layer_idx}.mlp.router."
            tensors = []
            for suffix in ("classifier.weight", "e_score_correction_bias"):
                key = prefix + suffix
                with safe_open(path / index[key], framework="pt", device="cpu") as shard:
                    tensors.append(shard.get_tensor(key))
            weight, bias = tensors
            if weight.shape != (total_experts, self.config.hidden_size) or bias.shape != (total_experts,):
                raise ValueError(f"Unexpected reference router shape in layer {layer_idx}")
            target = router.router.classifier.weight
            router.reference_router_weight = weight.to(target)
            router.reference_router_bias = bias.to(target)
            if self.reference_compute_selection is not None:
                router.reference_compute_ids = torch.tensor(
                    self.reference_compute_selection[layer_idx], dtype=torch.int32, device=target.device
                )
            if split_router_path:
                fp32_weight = router.reference_router_weight
                high = fp32_weight.to(torch.bfloat16)
                low = ((fp32_weight - high.float()) * 256).to(torch.bfloat16)
                router.reference_router_high = high.T.contiguous()
                router.reference_router_low = low.T.contiguous()
            router.reference_num_experts = num_experts
        logger.info("Loaded original LongCat MoE routing weights from %s", path)

    def get_embed_and_head(self):
        embed_tokens = self.model.embed_tokens
        if isinstance(embed_tokens, NgramEmbedding):
            embed_tokens = embed_tokens.word_embeder
        return embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        del self.model.embed_tokens.weight
        del self.lm_head.weight
        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.n_routed_experts,
        )

    def set_eagle3_layers_to_capture(self, layer_ids: Optional[List[int]] = None):
        if layer_ids is None:
            self.capture_aux_hidden_states = True
            num_layers = self.config.num_hidden_layers
            self.model.layers_to_capture = [2, num_layers // 2, num_layers - 3]
        else:
            self.capture_aux_hidden_states = True
            self.model.layers_to_capture = [val + 1 for val in layer_ids]


EntryClass = [LongcatFlashForCausalLM]
