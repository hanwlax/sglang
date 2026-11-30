"""CPU/Gloo checks for OE global-TP ownership, uneven DP rows and projection."""

import ast
import os
import tempfile
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "python/sglang/srt/layers/n_gram_embedding.py"


def load_class(namespace):
    tree = ast.parse(SOURCE.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NgramEmbedding")
    values = dict(torch=torch, nn=torch.nn, Parameter=torch.nn.Parameter,
                  ForwardBatch=object, _is_npu=False, **namespace)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), values)
    return values["NgramEmbedding"]


def check_allocation():
    zeros = torch.zeros

    class Embedding(torch.nn.Module):
        def __init__(self, num_embeddings, embedding_dim, use_attn_tp_group):
            super().__init__()
            self.tp_size = 1 if use_attn_tp_group else 8
            self.embedding_dim = embedding_dim
            self.weight = torch.nn.Parameter(zeros(num_embeddings // self.tp_size, embedding_dim))

    cls = load_class(dict(is_dp_attention_enabled=lambda: True, VocabParallelEmbedding=Embedding))
    with patch.object(torch, "zeros", lambda *a, **k: zeros(*a, **{**k, "device": "cpu"})):
        old = cls(64, 64, 8, 4, 5, 2)
        new = cls(64, 64, 8, 4, 5, 2, use_global_tp_for_oe=True)
    assert old.oe_embeder.weight.numel() == new.oe_embeder.weight.numel() * 8
    assert old.word_embeder.weight.shape == new.word_embeder.weight.shape
    assert old.oe_projection.shape == new.oe_projection.shape
    assert torch.equal(old.exclusive_oe_embedder_size_sums, new.exclusive_oe_embedder_size_sums)
    print("PASS OE allocation / 8, full vocabulary and projection sizes retained", flush=True)


def worker(rank, world, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=45))
    try:
        vocab, grams, hidden = 128, 16, 4
        full = ((torch.arange(vocab * hidden, dtype=torch.float32).view(vocab, hidden) - 200) / 16).bfloat16()
        projection = (torch.arange(grams * hidden * 8, dtype=torch.float32).view(grams, hidden, 8) / 128).bfloat16()
        shard_rows = vocab // world
        shard = full[rank * shard_rows:(rank + 1) * shard_rows]
        state = {}

        def gather(output, local, batch):
            if not sum(state["sizes"]):
                return
            width = max(state["sizes"])
            padded = torch.zeros((width, grams), dtype=local.dtype)
            padded[:len(local)] = local
            gathered = [torch.empty_like(padded) for _ in range(world)]
            dist.all_gather(gathered, padded)
            output.copy_(torch.cat([x[:n] for x, n in zip(gathered, state["sizes"])]))

        def scatter(local, global_values, batch):
            begin = sum(state["sizes"][:rank])
            local.copy_(global_values[begin:begin + len(local)])

        def reduce(values):
            dist.all_reduce(values)
            return values

        def embed(ids):
            start = rank * shard_rows
            mask = (ids >= start) & (ids < start + shard_rows)
            result = shard[(ids.long() - start).clamp(0, shard_rows - 1)]
            return result.masked_fill(~mask[..., None], 0)

        cls = load_class(dict(dp_gather_replicate=gather, dp_scatter=scatter,
                              get_global_dp_buffer_len=lambda: sum(state["sizes"])))
        owner = SimpleNamespace(use_global_tp_for_oe=True, n_grams=grams,
                                oe_embeder=SimpleNamespace(embedding_dim=hidden, weight=shard,
                                _embed_local_shard=embed, tp_group=SimpleNamespace(all_reduce=reduce)))
        for sizes in ([4] * world, [3, 0, 2, 1, 0, 4, 1, 2], [0] * world):
            state["sizes"] = sizes
            ids = (torch.arange(sizes[rank] * grams).reshape(-1, grams) + rank * 19) % vocab
            result = cls._lookup_oe(owner, ids, None)
            expected = full[ids].transpose(0, 1).contiguous()
            assert torch.equal(result, expected), (rank, sizes)
            assert torch.equal(torch.bmm(result, projection), torch.bmm(expected, projection))
        if rank == 0:
            print("PASS 8-rank Gloo: BS4/DP, uneven and idle DP, exact lookup and projection", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    check_allocation()
    with tempfile.TemporaryDirectory() as tmp:
        rendezvous = (Path(tmp) / "gloo.store").as_uri()
        mp.spawn(worker, args=(8, rendezvous), nprocs=8, join=True)
