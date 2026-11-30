"""Compare existing SFA kernels on LongCat's paged/shared-prefix decode shape."""

import argparse
import csv
import importlib.metadata
import json
from pathlib import Path

import torch


def make_inputs(*, batch=4, heads=64, kv_len=65668, shared=65536,
                page=128, pages=769, table_width=544, topk=2048,
                init=16, local=1024, seed=42):
    if (shared % page or kv_len <= topk or topk <= init + local
            or shared > kv_len or (kv_len + page - 1) // page > table_width):
        raise ValueError("Invalid shared-prefix/paged sparse dimensions")
    prefix_pages = shared // page
    private_pages = table_width - prefix_pages
    if 1 + prefix_pages + batch * private_pages > pages:
        raise ValueError("Not enough physical pages for shared prefix and private tails")
    rng = torch.Generator().manual_seed(seed)
    table = torch.empty(batch, table_width, dtype=torch.int32)
    for b in range(batch):
        table[b, :prefix_pages] = torch.arange(1, prefix_pages + 1)
        start = 1 + prefix_pages + b * private_pages
        table[b, prefix_pages:] = torch.arange(start, start + private_pages)
    indices = []
    for _ in range(batch):
        middle = torch.randperm(kv_len - local - init, generator=rng)[:topk - local - init] + init
        indices.append(torch.cat((torch.arange(init), middle,
                                  torch.arange(kv_len - local, kv_len))).sort().values)
    key = (torch.randn(pages, page, 1, 512, generator=rng) * 0.5).bfloat16()
    return dict(
        query=(torch.randn(batch, heads, 512, generator=rng) * 0.1).bfloat16(),
        query_rope=(torch.randn(batch, heads, 64, generator=rng) * 0.1).bfloat16(),
        key=key, value=key,
        key_rope=(torch.randn(pages, page, 1, 64, generator=rng) * 0.5).bfloat16(),
        sparse_indices=torch.stack(indices).to(torch.int32).unsqueeze(1),
        block_table=table,
        actual_seq_lengths_query=torch.arange(1, batch + 1, dtype=torch.int32),
        actual_seq_lengths_kv=torch.full((batch,), kv_len, dtype=torch.int32),
    )


def reference(data, scale):
    result = []
    for b in range(data["query"].shape[0]):
        ids = data["sparse_indices"][b, 0].long()
        page_size = data["key"].shape[1]
        physical = data["block_table"][b, ids // page_size].long()
        k = data["key"][physical, ids % page_size, 0].double()
        kr = data["key_rope"][physical, ids % page_size, 0].double()
        scores = (data["query"][b].double() @ k.T
                  + data["query_rope"][b].double() @ kr.T) * scale
        result.append(scores.softmax(-1) @ k)
    return torch.stack(result)


def metrics(actual, gold):
    if actual.shape != gold.shape or actual.dtype != torch.bfloat16:
        raise RuntimeError(f"Unexpected SFA output: {actual.shape}, {actual.dtype}")
    diff = actual.double() - gold
    finite = bool(torch.isfinite(actual).all())
    stats = {"finite": finite, "max_abs": diff.abs().max().item(),
             "rms_error": diff.square().mean().sqrt().item(),
             "relative_l2": (diff.norm() / gold.norm().clamp_min(1e-30)).item()}
    # Screening for these synthetic scaled inputs only; not a model accuracy
    # certificate or a universal SFA tolerance.
    stats["screen_pass"] = finite and stats["max_abs"] <= 1e-3 and stats["relative_l2"] <= 1e-2
    return stats


def kernel_stats(folder, repeats):
    rows = []
    for file in folder.rglob("kernel_details.csv"):
        with file.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                kind = row.get("Type", "")
                name = row.get("Name", "")
                if "sparseflashattention" in (kind + name).lower().replace("_", ""):
                    rows.append((name, float(row["Duration(us)"])))
    if not rows:
        raise RuntimeError(f"No SFA kernel task CSV found under {folder}; inspect export logs")
    return {"tasks": len(rows), "repeats": repeats,
            "task_names": sorted({name for name, _ in rows}),
            "task_sum_us_per_call": sum(t for _, t in rows) / repeats,
            "single_task_per_call": len(rows) == repeats}


def cpu_self_test():
    data = make_inputs(batch=2, heads=2, kv_len=160, shared=128, page=16,
                       pages=33, table_width=16, topk=64, init=8, local=32)
    assert torch.equal(data["block_table"][0, :8], data["block_table"][1, :8])
    assert not torch.equal(data["block_table"][0, 8:], data["block_table"][1, 8:])
    for ids in data["sparse_indices"][:, 0]:
        assert len(ids.unique()) == 64
        assert torch.isin(torch.arange(8), ids).all()
        assert torch.isin(torch.arange(128, 160), ids).all()
    data["query"].zero_()
    data["query_rope"].zero_()
    gold = reference(data, 0.15781141572701202)
    for b in range(2):
        ids = data["sparse_indices"][b, 0].long()
        k = data["key"][data["block_table"][b, ids // 16].long(), ids % 16, 0]
        torch.testing.assert_close(gold[b], k.double().mean(0).expand(2, -1), rtol=0, atol=1e-15)
    assert metrics(gold.bfloat16(), gold)["screen_pass"]
    print("PASS CPU page ownership, sink/local indices and FP64 attention reference")


def run(args):
    import torch_npu
    import sgl_kernel_npu

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = {"torch": torch.__version__, "torch_npu": torch_npu.__version__,
                "sgl_kernel_npu_file": sgl_kernel_npu.__file__, "args": vars(args).copy(),
                "input_kind": "synthetic BF16, shared prefix pages and private tails",
                "timing_kind": "NPU profiler task time; not end-to-end TPOT"}
    metadata["args"]["out"] = str(args.out)
    try:
        metadata["sgl_kernel_npu_version"] = importlib.metadata.version("sgl-kernel-npu")
    except importlib.metadata.PackageNotFoundError:
        metadata["sgl_kernel_npu_version"] = "unknown"
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    funcs = {"torch_npu": torch_npu.npu_sparse_flash_attention}
    if args.compare_sgl:
        # Use the installed native entry, not a dispatch wrapper from a possibly
        # different source revision. Record its schema to make the run auditable.
        try:
            funcs["sgl"] = torch.ops.npu.sgl_sparse_flash_attention
            metadata["sgl_operator_schemas"] = str(getattr(funcs["sgl"], "_schemas", "not exposed"))
        except AttributeError:
            metadata["sgl_skip"] = "Installed package does not register npu.sgl_sparse_flash_attention"
            print("SKIP_SGL", metadata["sgl_skip"], flush=True)
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    summary = []
    for case in ("small", "target"):
        small = case == "small"
        kwargs = (dict(batch=1, heads=64, kv_len=256, shared=128, page=128,
                       pages=4, table_width=2, topk=128, init=16, local=64) if small else {})
        banks = [make_inputs(**kwargs, seed=42 + bank) for bank in range(1 if small else args.cache_banks)]
        golds = [reference(data, args.scale) for data in banks]
        inputs = []
        for data in banks:
            data = {k: t.to(device) for k, t in data.items() if k != "value"}
            data["value"] = data["key"]
            inputs.append(data)
        for label, fn in funcs.items():
            folder = args.out / f"{case}_{label}"

            def invoke(bank, call=fn, case_inputs=inputs):
                return call(**case_inputs[bank % len(case_inputs)], scale_value=args.scale,
                          sparse_block_size=1, layout_query="TND", layout_kv="PA_BSND",
                          sparse_mode=3, attention_mode=2, return_softmax_lse=False)[0]

            checks = []
            for bank, gold in enumerate(golds):
                stats = metrics(invoke(bank).cpu(), gold)
                checks.append(stats)
                print("SFA_CHECK", json.dumps(dict(case=case, backend=label, bank=bank, **stats)), flush=True)
            if not all(s["screen_pass"] for s in checks):
                raise RuntimeError(f"Synthetic reference screening failed: {case}/{label}")
            for i in range(args.warmup):
                invoke(i)
            torch.npu.synchronize()
            with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.CPU,
                            torch_npu.profiler.ProfilerActivity.NPU],
                schedule=torch_npu.profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
                with_stack=False, record_shapes=True,
                experimental_config=torch_npu.profiler._ExperimentalConfig(
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level1),
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(folder)),
            ) as prof:
                invoke(0)
                torch.npu.synchronize()
                prof.step()  # WARMUP -> RECORD_AND_SAVE
                for i in range(args.repeats):
                    invoke(i)
                torch.npu.synchronize()
                prof.step()  # Export the complete active step before stopping.
            row = dict(case=case, backend=label, checks=checks,
                       cache_banks=len(inputs), query_shape=list(inputs[0]["query"].shape),
                       key_shape=list(inputs[0]["key"].shape),
                       indices_shape=list(inputs[0]["sparse_indices"].shape),
                       block_table_shape=list(inputs[0]["block_table"].shape),
                       **kernel_stats(folder, args.repeats))
            summary.append(row)
            (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
            print("SFA_PROFILE", json.dumps(row), flush=True)
        del invoke, inputs, banks, golds
        torch.npu.empty_cache()
    print("DONE: candidate screening only; no service backend was changed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-self-test", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare-sgl", action="store_true")
    parser.add_argument("--cache-banks", type=int, choices=[1, 4], default=4)
    parser.add_argument("--scale", type=float, default=0.15781141572701202)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.cpu_self_test:
        cpu_self_test()
    else:
        if args.out is None or args.repeats < 1 or args.warmup < 1:
            parser.error("Need --out and positive warmup/repeats")
        run(args)
