"""Test trees fitted at position 4095 on the 19 preceding archived prefill rows."""

import argparse
import json
from math import prod
from pathlib import Path

import activation_slices as slices
import torch
from gpqa_l0_reduction_orders import bf16, sum_orders, tree_splits
from gpqa_long_prefill import digest, publish
from gpqa_route_detail import rms

POSITIONS = list(range(4076, 4096))


def window(meta):
    pre = Path(meta["prefill"])
    history = slices.read(pre / "request.json")["input_ids"]
    if (
        len(history) != 4096
        or history[-1] != 444
        or digest(history) != meta["sha"]
        or slices.read(pre / "server.json")["model_path"] != meta["model"]
    ):
        raise ValueError(f"{pre}: different history or model")

    return prefill_window(pre, meta["sha"], POSITIONS)


def prefill_window(pre, sha, positions):
    def load(key, rank):
        path = slices.matrix_path(pre, key, rank)
        record = torch.load(path, map_location="cpu", weights_only=True)
        x = record["tensor"]
        if (
            record["identity"]["input_hash"] != sha
            or record["mode"] != "EXTEND"
            or record["rows"] != positions
            or x.shape != (len(positions), 30)
            or not x.is_floating_point()
            or not torch.equal(x.double(), x.bfloat16().double())
            or not torch.isfinite(x).all()
        ):
            raise ValueError(f"{path}: unexpected prefill rows")
        return x.float()

    def residual(stage):
        key = f"L0_{stage}.input.residual"
        captures = [
            load(key, tp)
            for tp in range(8)
            if slices.matrix_path(pre, key, tp).is_file()
        ]
        if not captures or any(not torch.equal(x, captures[0]) for x in captures[1:]):
            raise ValueError(f"{pre}: missing or inconsistent {key}")
        return captures[0]

    local = torch.stack([load("L0_attn0.local_output", tp) for tp in range(8)])
    return local, residual("attn0"), residual("moe")


def tree_at(mask, index):
    """Unrank the Cartesian products in sum_orders (right subtree varies fastest)."""
    if mask.bit_count() == 1:
        if index != 0:
            raise IndexError(index)
        return mask.bit_length() - 1
    for left, right in tree_splits(mask):
        nr = prod(range(1, 2 * right.bit_count() - 2, 2))
        size = prod(range(1, 2 * left.bit_count() - 2, 2)) * nr
        if index < size:
            return tree_at(left, index // nr), tree_at(right, index % nr)
        index -= size
    raise IndexError(index)


def predict(tree, local):
    if isinstance(tree, int):
        return local[tree]
    left, right = tree
    return bf16(predict(left, local) + predict(right, local))


def check(tree, operands):
    x, r, y = operands
    predicted = bf16(predict(tree, x) + r)
    matched = predicted == y
    per_row = matched[:-1].sum(1).tolist()
    return {
        "fit_row_exact": bool(matched[-1].all()),
        "holdout_exact_rows": sum(v == 30 for v in per_row),
        "holdout_exact_channels": sum(per_row),
        "holdout_rms": rms(predicted[:-1] - y[:-1]),
        "exact_channels_by_holdout_row": per_row,
    }


def analyze(prior):
    if (
        prior["old"]["sha"] != prior["new"]["sha"]
        or prior["old"]["model"] != prior["new"]["model"]
        or prior["old"]["prefill"] == prior["new"]["prefill"]
    ):
        raise ValueError(
            "expected two different captures of the same fixed history and checkpoint"
        )
    data = {name: window(prior[name]) for name in ("old", "new")}
    ox, oi, oy = data["old"]
    nx, ni, ny = data["new"]
    same_inputs = (ox == nx).all(0) & (oi == ni)
    different_outputs = oy != ny
    results = {
        "holdout_comparison": {
            "channels_with_same_inputs": int(same_inputs[:-1].sum()),
            "different_outputs_at_same_inputs": int(
                (different_outputs & same_inputs)[:-1].sum()
            ),
            "different_outputs": int(different_outputs[:-1].sum()),
        },
        "holdout_positions": POSITIONS[:-1],
        "channels_per_row": 30,
        "prefills": {k: prior[k]["prefill"] for k in data},
    }
    for name, (x, r, y) in data.items():
        sums = sum_orders(x[:, -1])
        indices = (bf16(sums + r[-1]) == y[-1]).all(1).nonzero().flatten().tolist()
        previous = prior["orders"][name + "_prefill"]
        if (
            len(sums) != previous["tested_trees"]
            or len(indices) != previous["exact_trees"]
        ):
            raise ValueError(f"{name}: anchor does not reproduce prior fit")
        candidates = []
        for i in indices:
            tree = tree_at((1 << len(x)) - 1, i)
            scores = {side: check(tree, ops) for side, ops in data.items()}
            if not scores[name]["fit_row_exact"]:
                raise ValueError(f"{name}: tree {i} disagrees with enumeration")
            candidates.append({"tree": tree, "tested_on": scores})
        results[name] = candidates
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, required=True, help="previous l0_orders_vs_*.json"
    )
    path = parser.parse_args().report
    result = analyze(slices.read(path))
    print("HOLDOUT_COMPARISON", json.dumps(result["holdout_comparison"]))
    for name in ("old", "new"):
        for item in result[name]:
            print("HOLDOUT", name, json.dumps(item, allow_nan=False))
        print(
            "SURVIVORS",
            name,
            sum(
                c["tested_on"][name]["holdout_exact_rows"] == len(POSITIONS) - 1
                for c in result[name]
            ),
            "of",
            len(result[name]),
        )
    dest = path.with_name(path.stem + "_holdout.json")
    publish(dest, json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("REPORT", dest)


if __name__ == "__main__":
    main()
