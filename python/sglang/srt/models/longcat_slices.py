"""Opt-in fixed-input LongCat diagnostics. Only the selected rectangle goes to disk."""

import hashlib
import json
import os
import re
from contextlib import ExitStack
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

import torch

ROOT = Path("/mnt/share/hanwlax/workspace/progress/longcat2_0/activation_slices")
ENABLED = os.environ.get("LONGCAT_CAPTURE_SLICES") == "1"
ACTIVE = ContextVar("longcat_activation_slices", default=None)


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


class Capture:
    def __init__(self, path, ids, parallel, layers):
        self.path = path
        self.count = len(ids)
        self.identity = {"input_hash": digest(ids)}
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
        window = value.detach()[low - start : high - start].reshape(len(rows), -1)[
            :, :30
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

    def hooks(self, model, stack):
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
        target = path / f"DONE_TP{cap.tp}.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest))
        tmp.replace(target)
        return output

    return wrapped
