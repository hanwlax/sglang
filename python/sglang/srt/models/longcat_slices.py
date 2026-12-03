"""Opt-in fixed-input LongCat diagnostics. Only the selected rectangle goes to disk."""

import hashlib
import json
import os
import re
from contextlib import ExitStack
from contextvars import ContextVar
from functools import partial, wraps
from pathlib import Path

import torch

ROOT = Path("/mnt/share/hanwlax/workspace/progress/longcat2_0/activation_slices")
ENABLED = os.environ.get("LONGCAT_CAPTURE_SLICES") == "1"
GRAPH_DECODE = ENABLED and os.environ.get("LONGCAT_CAPTURE_DECODE_GRAPH") == "1"
DENSE1_MATCH_MODE = os.environ.get("LONGCAT_CAPTURE_DENSE1_MATCH")
DENSE1_MATCH = GRAPH_DECODE and DENSE1_MATCH_MODE in ("1", "upstream")
ROUTE_DETAIL = GRAPH_DECODE and os.environ.get("LONGCAT_CAPTURE_ROUTE_DETAIL") == "1"
ROUTER_REPLAY = ROUTE_DETAIL and os.environ.get("LONGCAT_CAPTURE_ROUTER_REPLAY") == "1"
UPSTREAM_REPLAY = (
    ROUTER_REPLAY and os.environ.get("LONGCAT_CAPTURE_UPSTREAM_REPLAY") == "1"
)
UPSTREAM_ROWS = frozenset(
    {
        "L3_moe.input",
        "L3_moe.branch_with_identity",
        "L3_layer.output",
        "L4_attn0.input.residual",
        "L4_moe.input.residual",
    }
)
L3_RESIDUALS = UPSTREAM_REPLAY and os.environ.get("LONGCAT_CAPTURE_L3_RESIDUALS") == "1"
if L3_RESIDUALS:
    UPSTREAM_ROWS = UPSTREAM_ROWS.union(
        {
            "L3_layer.input",
            "L3_moe.input.residual",
            "L3_attn1.input.residual",
            "L3_dense1.input.residual",
        }
    )
DENSE1_RESIDUAL = GRAPH_DECODE and DENSE1_MATCH_MODE == "residual"
WIDE_ROWS = UPSTREAM_ROWS if UPSTREAM_REPLAY else frozenset()
if DENSE1_RESIDUAL:
    WIDE_ROWS = WIDE_ROWS.union(
        {
            "L1_layer.input",
            "L1_moe.input.residual",
            "L1_attn1.input.residual",
            "L1_dense1.input.residual",
            "L1_dense1.input",
        }
    )
L0_ORDER = GRAPH_DECODE and DENSE1_MATCH_MODE == "l0_order"
L0_PARTIAL = "L0_attn0.local_output"
if L0_ORDER:
    WIDE_ROWS = WIDE_ROWS.union(
        {
            L0_PARTIAL,
            "L0_attn0.input.residual",
            "L0_moe.input.residual",
            "L0_moe.input",
            *(f"L{i}_layer.output" for i in range(8)),
        }
    )
ACTIVE = ContextVar("longcat_activation_slices", default=None)
RECORDING = ContextVar("longcat_graph_buffers", default=None)


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


class GraphSlices:
    """The clone ops run on each replay. Only row zero belongs to the sole request."""

    def __init__(self, buffers, parallel, layers, physical_rows):
        self.buffers = buffers
        self.tp = parallel.tp_rank
        self.layers = layers
        self.physical_rows = physical_rows
        self.layer = 0
        buffers.update(tp=self.tp, layers=layers, matrices={}, shapes={})

    def save(self, stage, value):
        if value is None or not value.shape[0] or stage.endswith("index_slots"):
            return
        # TP0 owns the first logical row in both replicated and split layouts.
        # On other ranks only retain complete token-major attention matrices.
        if self.tp and (
            not stage.startswith(("attn0.", "attn1.", "self_attn."))
            or value.shape[0] != self.physical_rows
            or stage.endswith("residual")
        ):
            return
        key = f"L{self.layer}_{stage}"
        if key in WIDE_ROWS and (self.tp == 0 or (L0_ORDER and key == L0_PARTIAL)):
            self.buffers["shapes"][key + ".wide"] = list(value.shape)
            self.buffers["matrices"][key + ".wide"] = value.detach()[0].clone()
        self.buffers["shapes"][key] = list(value.shape)
        cols = value.shape[-1] if stage == "moe.selection_scores" else 30
        self.buffers["matrices"][key] = value.detach()[0].reshape(-1)[:cols].clone()


def decode_path(fb):
    rids = fb.rids or []
    if len(rids) == 1 and re.fullmatch(r"lcdecode-(int8|fp8)-[0-9a-f]{12}", rids[0]):
        path = ROOT / rids[0]
        if (path / "request.json").is_file():
            return path
    return None


def force_prefill_token(output, fb, input_ids, positions, rank):
    if fb.forward_mode.name != "EXTEND":
        return
    path = decode_path(fb)
    if path is None:
        return
    body = json.loads((path / "request.json").read_text())
    ids = body["input_ids"]
    pos = len(ids)
    token = json.loads((path / "target.json").read_text())["token"]
    if (
        fb.seq_lens.reshape(-1)[0].item() != pos
        or input_ids[:pos].tolist() != ids
        or positions[:pos].tolist() != list(range(pos))
    ):
        return
    # The sampler consumes this output with the scheduler's original batch,
    # whereas the eager forward runs with a separate batch view. Constrain
    # the single diagnostic row on the object that actually crosses the boundary.
    logits = output.next_token_logits
    if (
        output.next_token_logits_vocab_shard is not None
        or logits is None
        or logits.ndim != 2
        or logits.shape[0] == 0
        or not 0 <= token < logits.shape[1]
    ):
        return
    forced_logits = logits.clone()
    forced_logits[0].fill_(float("-inf"))
    forced_logits[0, token] = 0
    output.next_token_logits = forced_logits
    (path / f"PREFILL_TP{rank}.json").write_text(
        json.dumps({"prefix_hash": digest(ids), "position": pos, "forced": token})
    )


def after_graph_replay(func):
    if not GRAPH_DECODE:
        return func

    @wraps(func)
    def wrapped(backend, shape_key, static_forward_batch, **kwargs):
        result = func(backend, shape_key, static_forward_batch, **kwargs)
        fb = static_forward_batch
        path = decode_path(fb) if fb.forward_mode.name == "DECODE" else None
        if path is not None and backend._decode_runner.raw_bs == 1:
            buf = backend._longcat_slices.get(shape_key, {})
            if "observed" in buf:
                token, position, seq_len = [int(t.item()) for t in buf["observed"]]
                rank = buf["tp"]
                # Overlap scheduling may run ahead of HTTP completion.
                # Preserve the first replay even if another step is launched.
                target = path / f"decode_TP{rank}.pt"
                if target.exists():
                    return result
                data = {
                    "mode": "DECODE",
                    "graph_replay": True,
                    "tp": rank,
                    "layers": buf["layers"],
                    "graph_bs": backend._decode_runner.bs,
                    "attention_variant": getattr(shape_key, "attention_variant", None),
                    "position": position,
                    "token": token,
                    "seq_len": seq_len,
                    "shapes": buf["shapes"],
                    "matrices": {k: v.cpu() for k, v in buf["matrices"].items()},
                }
                if L0_ORDER:
                    data["worker_pid"] = os.getpid()
                tmp = target.with_suffix(".tmp")
                for key in (
                    "dense1_projection",
                    "attn1_o_proj",
                    "gate_up_proj",
                    "act_fn",
                    "dense1_norm",
                ):
                    if key in buf:
                        data[key] = router_to_cpu(buf[key])
                if "mc2" in buf:
                    data["mc2"] = {
                        k: v.cpu() if isinstance(v, torch.Tensor) else v
                        for k, v in buf["mc2"].items()
                    }
                if "router_replay" in buf:
                    data["router_replay"] = router_to_cpu(buf["router_replay"])
                torch.save(data, tmp)
                tmp.replace(target)
        return result

    return wrapped


class Capture:
    def __init__(self, path, ids, parallel, layers):
        self.path = path
        self.count = len(ids)
        self.identity = {"input_hash": digest(ids)}
        self.wide_l2_dense1 = L0_ORDER and (path / "wide_l2_dense1").is_file()
        self.tp = parallel.tp_rank
        self.size = parallel.tp_size
        self.layer = 0
        self.layers = layers
        self.stages = {}
        self.topology = {
            key: getattr(parallel, key)
            for key in (
                "tp_size",
                "attn_dp_size",
                "attn_tp_size",
                "moe_ep_size",
                "pp_size",
            )
        }

    def replay_attn0(self, partials):
        # Change only the last logical row before the existing TP collective.
        spec = self.path / "dense1_match.pt"
        if not spec.is_file():
            return partials
        replay = torch.load(spec, map_location="cpu", weights_only=True)
        if replay.get("stage") != "l0_order":
            return partials
        value = replay["outputs_by_tp"][self.tp]
        if (
            self.identity["input_hash"] != replay["prefix_sha256"]
            or self.size != 8
            or partials.shape != (self.count, 8192)
            or partials.dtype != torch.bfloat16
            or value.shape != (8192,)
            or value.dtype != partials.dtype
        ):
            raise ValueError("L0 order replay has a different history or tensor layout")
        self.write(
            "L0_attn0.original_local_output.wide",
            partials[-1:].detach().to(device="cpu", copy=True),
            [self.count - 1],
            list(partials.shape),
        )
        result = partials.clone()
        result[-1].copy_(value)
        return result

    def save(self, stage, value):
        if value is None:
            return
        key = f"L{self.layer}_{stage}"
        if key in self.stages:
            raise ValueError(f"duplicate stage {key}")
        shape = list(value.shape)
        n = shape[0]
        start = 0
        if n != self.count:
            if self.count % self.size or n != self.count // self.size:
                raise ValueError(
                    f"unknown token layout at {key}: {shape} vs {self.count}"
                )
            start = self.tp * n
        low = max(start, self.count - 20)
        high = start + n
        rows = list(range(low, high))
        self.stages[key] = {"shape": shape, "rows": rows}
        if not rows:
            return
        replay_dense_row = (
            self.wide_l2_dense1
            and self.layer == 2
            and stage
            in (
                "dense1.input",
                "mlps.1.gate_up_proj",
                "mlps.1.act_fn",
                "mlps.1.down_proj",
            )
        )
        if high == self.count and (
            replay_dense_row
            or (
                key in WIDE_ROWS
                and (
                    n != self.count or self.tp == 0 or (L0_ORDER and key == L0_PARTIAL)
                )
            )
        ):
            self.write(
                key + ".wide",
                value.detach()[-1:].to(device="cpu", copy=True),
                [self.count - 1],
                shape,
            )
        cols = shape[-1] if stage == "moe.selection_scores" else 30
        window = value.detach()[low - start : high - start].reshape(len(rows), -1)[
            :, :cols
        ]
        matrix = window.to(
            device="cpu", copy=True, memory_format=torch.contiguous_format
        )
        self.write(key, matrix, rows, shape)

    def write(self, key, matrix, rows, shape):
        record = {
            "tensor": matrix,
            "rows": rows,
            "identity": self.identity,
            "mode": "EXTEND",
            "route_mode": "natural",
            "shape": shape,
        }
        torch.save(record, self.path / "full" / f"full_{key}_TP{self.tp}.pt")

    def expert_map(self, state, config):
        """Replay only route *addresses* through the actual permutes, never expert values."""
        import torch.distributed as dist

        device = state.topk_ids.device
        ids = state.topk_ids.detach().cpu()
        weights = state.topk_weights.detach().cpu()
        group = state.group
        ranks = dist.get_process_group_ranks(group)
        if hasattr(state, "row_sizes"):
            positions = []
            for source, n in zip(ranks, state.row_sizes, strict=True):
                # Replicated token rows need only one source copy per expert group.
                positions.extend(self.source_positions(source, n, ranks[0]))
            global_ids = ids + config.moe_ep_rank * config.num_local_experts
            valid = ids < config.num_local_experts
        else:
            positions = self.source_positions(self.tp, ids.shape[0], ranks[0])
            global_ids = ids
            valid = ids >= 0
        pos = torch.tensor(positions, device=ids.device, dtype=torch.int64)[:, None]
        valid = valid & (weights != 0) & (pos >= max(0, self.count - 20))
        # Pack logical position and global expert into an int64 for the debug exchange.
        tags = torch.where(valid, (pos << 32) | global_ids.long(), -1).reshape(-1)
        reverse = state.expanded_row_idx.detach().cpu().reshape(-1).long()
        if hasattr(state, "row_sizes"):
            selected = tags >= 0
            offsets = reverse[selected].cpu().tolist()
            labels = tags[selected].cpu().tolist()
        else:
            # Source->wire and wire->local-expert maps are also used by combine.
            wire = torch.full(
                (sum(state.input_splits),), -1, dtype=torch.int64, device=ids.device
            )
            selected = tags >= 0
            wire[reverse[selected]] = tags[selected]
            wire = wire.to(device)
            received = wire.new_empty(sum(state.output_splits))
            dist.all_to_all_single(
                received, wire, state.output_splits, state.input_splits, group=group
            )
            received = received.cpu()
            selected = received >= 0
            offsets = (
                state.local_expanded_row_idx.detach()
                .cpu()
                .reshape(-1)[selected]
                .tolist()
            )
            labels = received[selected].cpu().tolist()
        groups = {}
        for tag, offset in zip(labels, offsets, strict=True):
            groups.setdefault(tag & 0xFFFFFFFF, []).append((tag >> 32, offset))
        for entries in groups.values():
            entries.sort()
        return groups

    def source_positions(self, rank, n, first_replica):
        if n == self.count:
            return range(n) if rank == first_replica else [-1] * n
        if n * self.size == self.count:
            return range(rank * n, (rank + 1) * n)
        raise ValueError(f"unknown expert input row layout: rank={rank} rows={n}")

    def expert_values(self, groups, stage, value, *, operand=False, scale=None):
        if value is None:
            return
        for expert, entries in groups.items():
            rows, offsets = map(list, zip(*entries))
            key = f"L{self.layer}_moe.expert{expert}.{stage}"
            if len(rows) != len(set(rows)):
                raise ValueError(f"ambiguous token/expert address at {key}")
            # Slice channels before indexing. Byte views also support FP8 devices.
            flat = value.detach().reshape(value.shape[0], -1)[:, :30]
            raw = flat.view(torch.uint8) if flat.element_size() == 1 else flat
            selected = raw[offsets].to("cpu").contiguous().view(flat.dtype)
            self.stages[key] = {"shape": list(value.shape), "rows": rows}
            self.write(key, selected, rows, list(value.shape))
            if operand:
                physical = None
                if scale is None and value.dtype in (
                    torch.float16,
                    torch.bfloat16,
                    torch.float32,
                ):
                    physical = selected
                elif (
                    value.dtype == torch.int8
                    and scale is not None
                    and scale.is_floating_point()
                    and scale.element_size() >= 2
                    and scale.numel() == value.shape[0]
                ):
                    per_token = scale.reshape(-1)[offsets].detach().cpu().float()
                    physical = selected.float() * per_token[:, None]
                if physical is not None:
                    real_key = key + ".dequantized"
                    self.stages[real_key] = self.stages[key]
                    self.write(real_key, physical, rows, list(value.shape))

    def save_dense_gemm(
        self, stage, x, codes, scales, weight, weight_scale, bias, output
    ):
        path = self.path / f"L2_{stage}_gemm_TP{self.tp}.pt"
        if (
            bias is not None
            or x.shape != (self.count, weight.shape[1])
            or path.exists()
        ):
            raise ValueError(f"unexpected L2 {stage} GEMM invocation")
        torch.save(
            {
                **self.identity,
                "tp": self.tp,
                "position": self.count - 1,
                "input": x[-1].detach().cpu().clone(),
                "codes": codes[-1].detach().view(torch.uint8).cpu().clone(),
                "scales": scales[-1].detach().cpu().clone(),
                "weight_codes": weight.detach().view(torch.uint8).cpu().contiguous(),
                "weight_scales": weight_scale.detach().cpu().contiguous(),
                "output": output[-1].detach().cpu().clone(),
                "weight_dtype": str(weight.dtype),
                "code_dtype": str(codes.dtype),
            },
            path,
        )

    def hooks(self, model, stack):
        if isinstance(self, Capture) and L0_ORDER:
            for stage, module_name in (("gate", "gate_up_proj"), ("down", "down_proj")):
                if (self.path / f"native_l2_{stage}").is_file():
                    from sglang.kernels.ops.gemm.npu_block_fp8 import GATE_GEMM_CAPTURE

                    module = getattr(model.layers[2].mlps[1], module_name)
                    token = GATE_GEMM_CAPTURE.set(
                        (module.weight, partial(self.save_dense_gemm, stage))
                    )
                    stack.callback(GATE_GEMM_CAPTURE.reset, token)
                    break
        if DENSE1_RESIDUAL and self.tp == 0 and len(model.layers) > 1:
            norm = model.layers[1].post_attention_layernorm[1]
            params = {
                "weight": norm.weight.detach(),
                "eps": norm.variance_epsilon,
                "pid": os.getpid(),
            }
            if isinstance(self, GraphSlices):
                self.buffers["dense1_norm"] = params
            else:
                torch.save(
                    dict(router_to_cpu(params), **self.identity),
                    self.path / "dense1_norm.pt",
                )
        if GRAPH_DECODE and (
            DENSE1_MATCH_MODE in ("o_proj_tp8", "o_proj_tp8_operands")
            or (DENSE1_MATCH_MODE == "o_proj_tp2_native" and self.tp == 2)
            or (DENSE1_MATCH_MODE == "o_proj" and self.tp == 6)
        ):
            dense1_match_hooks(
                self, model.layers[0].self_attn[1].o_proj, stack, "attn1_o_proj"
            )
        if DENSE1_MATCH and self.tp == 0 and len(model.layers) > 1:
            mlp = model.layers[1].mlps[1]
            if DENSE1_MATCH_MODE == "upstream":
                dense1_match_hooks(self, mlp.gate_up_proj, stack, "gate_up_proj")
                dense1_match_hooks(self, mlp.act_fn, stack, "act_fn")
            else:
                dense1_match_hooks(self, mlp.down_proj, stack)
        if UPSTREAM_REPLAY and len(model.layers) > 4:
            self.router_norm = model.layers[4].post_attention_layernorm[0]
        # Only modules with a token-major output. Expert-sorted buffers require a
        # different row map and must never pass through this generic hook.
        for layer in model.layers:
            for suffix, module in layer.named_modules():
                if not re.fullmatch(
                    r"mlps\.[01]\.(gate_up_proj|act_fn|down_proj)"
                    r"|self_attn\.[01]\.(fused_qkv_a_proj_with_mqa|q_b_proj|o_proj)"
                    r"|self_attn\.[01]\.indexer\.(wq_b|wk|weights_proj|k_norm)",
                    suffix,
                ):
                    continue

                def record(mod, args, out, stage=suffix):
                    self.save(stage, out[0] if isinstance(out, tuple) else out)

                stack.callback(module.register_forward_hook(record).remove)


def dense1_match_hooks(cap, module, stack, key="dense1_projection"):
    graph = isinstance(cap, GraphSlices)
    if graph and cap.physical_rows != 8:
        return
    spec = None if graph else cap.path / "dense1_match.pt"
    if not graph and (cap.count != 4096 or not spec.is_file()):
        return
    match = None if graph else torch.load(spec, map_location="cpu", weights_only=True)
    output_override = None
    filename = f"{key}.pt"
    if not graph and DENSE1_MATCH_MODE == "o_proj_tp8" and key == "attn1_o_proj":
        if match.get("stage") == "o_proj_tp8_output":
            output_override = match["outputs_by_tp"][cap.tp]
        elif match.get("stage") == "o_proj_tp8":
            match = dict(match, stage=key, input=match["inputs_by_tp"].get(cap.tp))
        else:
            return
        filename = f"{key}_TP{cap.tp}.pt"
    record = {
        "pid": os.getpid(),
        "tp": cap.tp,
        "method": type(getattr(module, "quant_method", module)).__name__,
        "weight_dtype": str(getattr(getattr(module, "weight", None), "dtype", None)),
    }
    row = 0 if graph else -1

    if key == "attn1_o_proj" and DENSE1_MATCH_MODE in (
        "o_proj_tp2_native",
        "o_proj_tp8_operands",
    ):
        from sglang.kernels.ops.gemm.npu_block_fp8 import QUANT_ROW_CAPTURE

        replacements = None
        if not graph:
            if DENSE1_MATCH_MODE == "o_proj_tp8_operands":
                if match.get("stage") == "o_proj_tp8":
                    match = dict(
                        match, stage=key, input=match["inputs_by_tp"].get(cap.tp)
                    )
                elif match.get("stage") == "o_proj_tp8_operands":
                    replacements = match["operands_by_tp"][cap.tp]
                else:
                    return
                filename = f"{key}_TP{cap.tp}.pt"
            elif match.get("stage") != key:
                return

        def capture_quantized(qx, scales):
            # These are private results of this invocation of dynamic_block_quant.
            for name, target in (
                ("native_code_bytes", qx[row].detach().view(torch.uint8)),
                ("native_scales", scales[row].detach()),
            ):
                record[name] = target.clone()
                if replacements is not None:
                    if name in replacements:
                        value = replacements[name]
                        if target.shape != value.shape or target.dtype != value.dtype:
                            raise ValueError(f"{name}: quantized row layout differs")
                        target.copy_(value)
                    record["used_" + name] = target.clone()

        token = QUANT_ROW_CAPTURE.set((module.weight, capture_quantized))
        stack.callback(QUANT_ROW_CAPTURE.reset, token)

    replace_input = not graph and match.get("stage", "dense1_projection") == key

    def capture_input(mod, args):
        x = args[0]
        if x.ndim != 2 or (not graph and x.shape[0] != cap.count):
            raise ValueError(
                "expected replicated prefill token rows or a graph input matrix"
            )
        record["input_shape"] = list(x.shape)
        if not graph:
            record["original"] = x[row].detach().cpu().clone()
            if match["prefix_sha256"] != cap.identity["input_hash"]:
                raise ValueError("wrong dense1 match history")
            # Give both tagged prefills the same allocation and layout.
            x = x.clone()
            if replace_input and match["input"] is not None:
                value = match["input"]
                if value.shape != x[row].shape or value.dtype != x.dtype:
                    raise ValueError("dense1 match input layout or dtype differs")
                x[row].copy_(value)
        record["input"] = x[row].detach().clone()
        return None if graph else (x, *args[1:])

    def capture_output(mod, args, out):
        y = out[0] if isinstance(out, tuple) else out
        if output_override is not None:
            if (
                y.ndim != 2
                or y.shape[0] != cap.count
                or output_override.shape != y[row].shape
                or output_override.dtype != y.dtype
            ):
                raise ValueError("O projection output row layout or dtype differs")
            record["original_output"] = y[row].detach().clone()
            y = y.clone()
            y[row].copy_(output_override)
        record["output_shape"] = list(y.shape)
        record["output"] = y[row].detach().clone()
        if graph:
            cap.buffers[key] = record
        else:
            torch.save(
                dict(router_to_cpu(record), **cap.identity),
                cap.path / filename,
            )
        if output_override is not None:
            return (y, *out[1:]) if isinstance(out, tuple) else y

    stack.callback(module.register_forward_pre_hook(capture_input).remove)
    stack.callback(module.register_forward_hook(capture_output).remove)


def router_to_cpu(record):
    return {
        key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
        for key, value in record.items()
    }


def capture_router(moe, x, logits):
    cap = ACTIVE.get()
    if cap is None or cap.layer != 4:
        return
    graph = isinstance(cap, GraphSlices)
    if graph:
        if cap.tp != 0:
            return
        row = 0
    else:
        # Choose a single owner of the last logical row, including replicated layouts.
        if x.shape[0] == cap.count:
            owner = 0
        elif x.shape[0] * cap.size == cap.count:
            owner = cap.size - 1
        else:
            raise ValueError(f"unknown L4 router layout: {x.shape} vs {cap.count}")
        if cap.tp != owner:
            return
        row = x.shape[0] - 1
    config = moe.topk.topk_config
    linear = moe.router.classifier
    record = {
        "tp": cap.tp,
        "local_row": row,
        "rows": x.shape[0],
        "input": x[row].detach().clone(),
        "logits": logits[row].detach().clone(),
        "weight": linear.weight,
        "bias": linear.bias,
        "correction_bias": config.correction_bias,
        "scoring_func": config.scoring_func,
    }
    if UPSTREAM_REPLAY:
        record["norm_weight"] = cap.router_norm.weight
        record["norm_eps"] = cap.router_norm.variance_epsilon
    if graph:
        # Only the two row clones execute on replay. Copy static parameters to
        # host after a matching diagnostic request has actually replayed.
        cap.buffers["router_replay"] = record
    else:
        torch.save(
            dict(router_to_cpu(record), **cap.identity), cap.path / "router_L4.pt"
        )


def tap(stage, value):
    cap = ACTIVE.get()
    if cap is not None:
        cap.save(stage, value)


def trace_forward(func):
    if not ENABLED:
        return func

    @wraps(func)
    def wrapped(model, input_ids, positions, forward_batch, *args, **kwargs):
        from sglang.srt.runtime_context import get_parallel

        buffers = RECORDING.get()
        mode = forward_batch.forward_mode.name
        if buffers is not None and mode == "DECODE":
            cap = GraphSlices(
                buffers, get_parallel(), len(model.layers), input_ids.numel()
            )
            buffers["observed"] = tuple(
                x.reshape(-1)[0].clone()
                for x in (input_ids, positions, forward_batch.seq_lens)
            )
            with ExitStack() as stack:
                stack.callback(ACTIVE.reset, ACTIVE.set(cap))
                Capture.hooks(cap, model, stack)
                return func(model, input_ids, positions, forward_batch, *args, **kwargs)
        rids = forward_batch.rids or []
        if (
            len(rids) != 1
            or not re.fullmatch(r"lcslice-(int8|fp8)-[0-9a-f]{12}", rids[0])
            or forward_batch.forward_mode.name != "EXTEND"
        ):
            return func(model, input_ids, positions, forward_batch, *args, **kwargs)
        path = ROOT / rids[0]
        if not (path / "request.json").is_file():
            return func(model, input_ids, positions, forward_batch, *args, **kwargs)
        request = json.loads((path / "request.json").read_text())
        ids = input_ids.detach().cpu().tolist()
        parallel = get_parallel()
        if (
            ids != request["input_ids"]
            or positions.detach().cpu().tolist() != list(range(len(ids)))
            or parallel.attn_dp_size != 1
            or parallel.attn_tp_size != parallel.tp_size
            or parallel.pp_size != 1
        ):
            # Chunking / prefix hits: ordinary inference continues. Client detects
            # missing manifests rather than pairing unrelated token positions.
            return func(model, input_ids, positions, forward_batch, *args, **kwargs)
        cap = Capture(path, ids, parallel, len(model.layers))
        with ExitStack() as stack:
            stack.callback(ACTIVE.reset, ACTIVE.set(cap))
            cap.hooks(model, stack)
            output = func(model, input_ids, positions, forward_batch, *args, **kwargs)
        manifest = dict(
            schema=1,
            **cap.identity,
            tp=cap.tp,
            topology=cap.topology,
            layers=cap.layers,
            stages=cap.stages,
        )
        if L0_ORDER:
            manifest["worker_pid"] = os.getpid()
        target = path / f"DONE_TP{cap.tp}.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest))
        tmp.replace(target)
        return output

    return wrapped
