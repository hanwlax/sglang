"""Capture the same uncached prefix and compare real-route activation rectangles."""

import argparse
import hashlib
import json
import re
import sys
import uuid
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path("/mnt/share/hanwlax/workspace/progress/longcat2_0/activation_slices")
FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "test/manual/ascend/longcat2_baseline/fixtures/eliza_853.json"
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def capture(
    args,
    *,
    dense1_match=None,
    wide_l2_dense1=False,
    native_l2_gate=False,
    native_l2_down=False,
):
    fixture = read(args.ids)
    ids = fixture["prompt_ids"] if isinstance(fixture, dict) else fixture
    if not isinstance(ids, list) or any(type(i) != int or i < 0 for i in ids):
        raise ValueError("expected token ID list or fixture with prompt_ids")
    ids = ids[: args.tokens]
    if len(ids) < 20 or len(ids) % args.tp:
        raise ValueError("use >=20 tokens and a token count divisible by TP")
    rid = f"lcslice-{args.label}-{uuid.uuid4().hex[:12]}"
    path = ROOT / rid
    (path / "full").mkdir(parents=True)
    body = {
        "rid": rid,
        "cache_salt": rid,
        "input_ids": ids,
        "sampling_params": {"temperature": 0, "max_new_tokens": 1},
    }
    if native_l2_gate:
        (path / "native_l2_gate").touch()
    if native_l2_down:
        (path / "native_l2_down").touch()
    if wide_l2_dense1:
        (path / "wide_l2_dense1").touch()
    if dense1_match is not None:
        import torch

        torch.save(dense1_match, path / "dense1_match.pt")
    (path / "request.json").write_text(json.dumps(body))
    # This also preserves the resolved model path, backend and topology for audit.
    base = args.url.rstrip("/")
    with urlopen(base + "/server_info", timeout=30) as resp:
        info = json.load(resp)
    (path / "server.json").write_text(json.dumps(info, indent=2))
    validate_service(info, args.label, args.tp)
    print(
        f"RID {rid}  rows={len(ids) - 20}..{len(ids) - 1}  {path}",
        file=sys.stderr,
        flush=True,
    )
    req = Request(
        base + "/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=args.timeout) as resp:
        (path / "response.json").write_bytes(resp.read())
    ranks = manifests(path)
    if len(ranks) != args.tp:
        raise ValueError(f"expected {args.tp} workers, got {len(ranks)}")
    for layer in range(ranks[0]["layers"]):
        prefix = f"L{layer}_"
        stages = {
            key
            for item in ranks.values()
            for key, desc in item["stages"].items()
            if key.startswith(prefix) and desc["rows"]
        }
        print(
            f"block {layer}: {len(stages)} sampled nodes, "
            f"{sum(key.endswith('.w2') for key in stages)} routed experts",
            file=sys.stderr,
        )
    print(path)
    return path


def validate_service(info, label, tp):
    if (
        info.get("moe_a2a_backend") != "ascend_ops"
        or info.get("attn_dp_size") != 1
        or info.get("tp_size") != tp
        or info.get("tp_size") != info.get("ep_size")
        or info.get("pp_size") != 1
        or info.get("dcp_size", 1) != 1
        or info.get("attn_cp_size", 1) != 1
        or info.get("nnodes") != 1
        or info.get("speculative_algorithm") is not None
    ):
        raise ValueError(
            "capture expects one node, TP=EP, attention DP/CP/DCP/PP=1, ascend_ops, NEXTN off"
        )
    quant = info.get("quantization")
    if quant is None:
        quant = read(Path(info["model_path"]) / "config.json")["quantization_config"][
            "quant_method"
        ]
    if quant.replace("_", "-") != {"int8": "compressed-tensors", "fp8": "fp8"}[label]:
        raise ValueError(f"{label} does not match loaded quantization {quant}")


def manifests(path):
    ranks = {}
    ids = read(path / "request.json")["input_ids"]
    sha = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    for file in path.glob("DONE_TP*.json"):
        item = read(file)
        rank = item["tp"]
        if rank in ranks or item["input_hash"] != sha or item["schema"] != 1:
            raise ValueError(f"manifest identity mismatch: {file}")
        ranks[rank] = item
    if 0 not in ranks:
        raise ValueError(
            f"no completed TP0 capture at {path}; check env, cache, chunk size and RID"
        )
    meta = ranks[0]
    if set(ranks) != set(range(meta["topology"]["tp_size"])):
        raise ValueError(f"incomplete TP manifests at {path}")
    for rank, item in ranks.items():
        if item["topology"] != meta["topology"] or item["layers"] != meta["layers"]:
            raise ValueError(f"inconsistent topology/layer count at TP{rank}")
        for key, desc in item["stages"].items():
            if desc["rows"] and not matrix_path(path, key, rank).is_file():
                raise ValueError(f"missing matrix at {key} TP{rank}")
    expected = set(range(max(0, len(ids) - 20), len(ids)))
    for layer in range(meta["layers"]):
        for stage in (
            "layer.input",
            "layer.output",
            "attn0.local_output",
            "attn1.local_output",
            "dense0.output",
            "dense1.output",
            "moe.router_logits",
            "moe.route_ids",
            "moe.combine",
            "moe.branch_with_identity",
            "dense0.input",
            "dense1.input",
        ):
            key = f"L{layer}_{stage}"
            covered = {
                r
                for item in ranks.values()
                for r in item["stages"].get(key, {}).get("rows", [])
            }
            if covered != expected:
                raise ValueError(
                    f"incomplete token coverage for {key}: {sorted(covered)}"
                )
    return ranks


def matrix_path(path, key, rank):
    return path / "full" / f"full_{key}_TP{rank}.pt"


def metrics(a, b):
    import torch

    a, b = a.double(), b.double()
    good = torch.isfinite(a) & torch.isfinite(b)
    out = {"elements": a.numel(), "nonfinite": int((~good).sum())}
    if not good.any():
        return out
    a, b = a[good], b[good]
    err = (b - a).abs()
    worst = err.argmax().item()
    norm = a.norm().item()
    return dict(
        **out,
        unequal=int((err != 0).sum()),
        base_rms=a.square().mean().sqrt().item(),
        fp8_rms=b.square().mean().sqrt().item(),
        rms_error=err.square().mean().sqrt().item(),
        relative_l2=err.norm().item() / norm if norm else None,
        max_abs=err[worst].item(),
        int8_at_max=a[worst].item(),
        fp8_at_max=b[worst].item(),
    )


def comparison_rows(left, right):
    import torch

    if not left.name.startswith("lcslice-int8-") or not right.name.startswith(
        "lcslice-fp8-"
    ):
        raise ValueError(
            "pass the INT8 capture directory first and the FP8 directory second"
        )
    ranks, other = manifests(left), manifests(right)
    sa, sb = read(left / "server.json"), read(right / "server.json")
    for field in (
        "moe_a2a_backend",
        "moe_ascend_ops_config",
        "kv_cache_dtype",
        "dtype",
        "attention_backend",
        "enable_attn_tp_input_scattered",
    ):
        if sa.get(field) != sb.get(field):
            raise ValueError(f"deployment mismatch: {field}")
    for field in ("topology", "layers", "input_hash"):
        if ranks[0][field] != other[0][field]:
            raise ValueError(f"cannot align runs: different {field}")
    for rank in sorted(ranks):
        ls, rs = ranks[rank]["stages"], other[rank]["stages"]
        for key in sorted(ls.keys() | rs.keys()):
            result = {"tp": rank, "node": key}
            if key not in ls or key not in rs:
                yield dict(**result, status="only_INT8" if key in ls else "only_FP8")
                continue
            expert = re.search(r"_moe\.expert\d+\.", key)
            ga, gb = ls[key], rs[key]
            if ga["shape"][1:] != gb["shape"][1:] or (not expert and ga != gb):
                yield dict(**result, status="layout_mismatch", int8=ga, fp8=gb)
                continue
            rows = sorted(set(ga["rows"]) & set(gb["rows"]))
            if not rows and not ga["rows"] and not gb["rows"]:
                continue
            result.update(
                common_rows=len(rows),
                int8_rows=len(ga["rows"]),
                fp8_rows=len(gb["rows"]),
            )
            if not rows:
                yield dict(**result, status="no_common_rows")
                continue

            def load(path, name, desc, *, rank=rank, rows=rows):
                m = torch.load(
                    matrix_path(path, name, rank), map_location="cpu", weights_only=True
                )
                if (
                    m["rows"] != desc["rows"]
                    or m["identity"]["input_hash"] != ranks[0]["input_hash"]
                ):
                    raise ValueError(
                        f"payload metadata mismatch: {path}/{name}, TP{rank}"
                    )
                t = m["tensor"]
                take = [desc["rows"].index(i) for i in rows]
                if t.element_size() == 1:
                    return t.view(torch.uint8)[take].view(t.dtype)
                return t[take]

            # Some Torch builds lack FP8 indexing on CPU.
            a, b = load(left, key, ga), load(right, key, gb)
            if key.endswith(("route_ids", "dispatch_ids", "index_slots")):
                sets = [
                    ({i for i in x if i >= 0}, {i for i in y if i >= 0})
                    for x, y in zip(a.tolist(), b.tolist())
                ]
                result.update(
                    unequal_slots=int((a != b).sum()),
                    slots=a.numel(),
                    equal_rows=int((a == b).all(dim=1).sum()),
                    equal_id_sets=sum(x == y for x, y in sets),
                    common_distinct_ids=[len(x & y) for x, y in sets],
                )
            elif key.endswith("moe.route_weights"):
                ids = key.replace("route_weights", "route_ids")
                ia, ib = load(left, ids, ls[ids]), load(right, ids, rs[ids])
                match = ia[:, :, None] == ib[:, None, :]
                row, ca, cb = match.nonzero(as_tuple=True)
                result.update(metrics(a[row, ca], b[row, cb]))
            elif key.endswith("moe.dispatch_weights"):
                result.update(status="use_pre_mask_route_weights_for_expert_alignment")
            elif (
                not a.is_floating_point()
                or not b.is_floating_point()
                or min(a.element_size(), b.element_size()) == 1
            ):
                result.update(
                    status="encoded_values",
                    int8_dtype=str(a.dtype),
                    fp8_dtype=str(b.dtype),
                )
            else:
                result.update(metrics(a, b))
            yield result


def compare(args):
    for row in comparison_rows(args.int8, args.fp8):
        print(json.dumps(row, allow_nan=False))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="cmd", required=True)
    cap = subs.add_parser("capture")
    cap.add_argument("label", choices=["int8", "fp8"])
    cap.add_argument("--ids", type=Path, default=FIXTURE)
    cap.add_argument("--tokens", type=int, default=128)
    cap.add_argument("--tp", type=int, default=8)
    cap.add_argument("--url", default="http://127.0.0.1:10086")
    cap.add_argument("--timeout", type=int, default=1800)
    diff = subs.add_parser("compare")
    diff.add_argument("int8", type=Path)
    diff.add_argument("fp8", type=Path)
    args = cli.parse_args()
    if args.cmd == "capture":
        if args.tp < 1 or args.tokens < 20:
            cli.error("--tp must be positive and --tokens >= 20")
        capture(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
