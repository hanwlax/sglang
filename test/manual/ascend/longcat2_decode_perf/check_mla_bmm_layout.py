"""Check old/new MLA weight layouts with the existing NPU BMM; no timing."""

import argparse
import ast
import json
from pathlib import Path

import torch


SOURCE = Path(__file__).resolve().parents[4] / "python/sglang/srt/models/longcat_flash.py"


def load_layout_helper(source=SOURCE):
    # Execute the actual pure tensor helper without importing/bootstrapping the
    # distributed model. This does not test the model's loader lifecycle.
    tree = ast.parse(source.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == "_prepare_longcat_mla_bmm_weights")
    values = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), values)
    return values[node.name]


def check(device, tokens):
    import torch_npu

    prepare = load_layout_helper()
    rng = torch.Generator().manual_seed(42)
    # Same head/dimension layout as the measured TP1 attention. These are
    # synthetic BF16 derived weights, not checkpoint/FP8 dequantization checks.
    fused = torch.randn(64, 256, 512, generator=rng, dtype=torch.bfloat16).to(device)
    wk, wv = fused.split([128, 128], dim=1)
    old = prepare(wk, wv, contiguous=False)
    new = prepare(wk, wv, contiguous=True)
    assert all(torch.equal(a, b) for a, b in zip(old, new))
    assert all(w.is_contiguous() for w in new)
    failures = []
    for count in tokens:
        q = torch.randn(count, 64, 192, generator=rng, dtype=torch.bfloat16).to(device)[..., :128]
        a = torch.randn(count, 64, 512, generator=rng, dtype=torch.bfloat16).to(device)
        for label, x, weights in (("QK", q, (old[0], new[0])), ("V", a, (old[1], new[1]))):
            outputs = [torch_npu.npu_transpose_batchmatmul(
                x, w, perm_x1=(1, 0, 2), perm_x2=(0, 1, 2), perm_y=(1, 0, 2)
            ) for w in weights]
            torch.npu.synchronize()
            before, after = (t.cpu() for t in outputs)
            diff = before.float() - after.float()
            finite = all(torch.isfinite(t).all().item() for t in (before, after))
            equal = finite and torch.equal(before, after)
            print("LAYOUT_CHECK", json.dumps({
                "part": label, "tokens": count, "finite": finite, "exact": equal,
                "different_elements": (before != after).sum().item(),
                "elements": before.numel(), "max_abs": diff.abs().max().item(),
                "rms_error": diff.square().mean().sqrt().item(),
                "old_stride": weights[0].stride(), "new_stride": weights[1].stride(),
            }), flush=True)
            if not equal:
                failures.append((label, count))
    if failures:
        raise SystemExit(f"Do not enable the layout experiment: parity failed for {failures}")
    print("PASS synthetic BF16 layout/BMM parity; service graph/performance remain to be checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 4, 8])
    args = parser.parse_args()
    if any(n < 1 or n > 32 for n in args.tokens):
        parser.error("--tokens must be in 1..32")
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    check(torch.device(f"npu:{args.device}"), args.tokens)
