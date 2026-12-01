"""Compare one real NPU graph decode per fixed GPQA history on two TP8 models."""

import argparse
import json
import time
import uuid
from pathlib import Path
from urllib.request import Request, urlopen

import activation_slices as slices
import torch
from gpqa_long_prefill import LENGTHS, check_capacity, digest, fixed, publish

TP = 8
LAYERS = 8
BOUNDARIES = (
    "layer.input",
    "layer.output",
    "attn0.local_output",
    "attn1.local_output",
    "moe.route_ids",
    "moe.combine",
    "dense0.output",
    "dense1.output",
)


def service(info, label):
    slices.validate_service(info, label, TP)
    check_capacity(info)
    graph = (info.get("cuda_graph_config") or {}).get("decode") or {}
    if (
        info.get("disable_cuda_graph")
        or info.get("disable_decode_cuda_graph")
        or graph.get("backend") == "disabled"
    ):
        raise ValueError("enable the NPU decode graph")


def verify(path, label, history):
    info = slices.read(path / "server.json")
    service(info, label)
    pos, token = len(history) - 1, history[-1]
    body = slices.read(path / "request.json")
    if (
        not path.name.startswith(f"lcdecode-{label}-")
        or body["rid"] != path.name
        or body["input_ids"] != history[:-1]
        or slices.read(path / "target.json") != {"token": token}
    ):
        raise ValueError(f"{path}: wrong request or target")
    output = slices.read(path / "response.json")
    emitted = output.get("output_ids")
    if not isinstance(emitted, list) or len(emitted) != 2 or emitted[0] != token:
        raise ValueError(
            f"{path}: expected forced first token {token} and one natural successor, got {emitted}"
        )
    ranks = []
    for rank in range(TP):
        pre = path / f"PREFILL_TP{rank}.json"
        pt = path / f"decode_TP{rank}.pt"
        if not pre.is_file() or not pt.is_file():
            raise ValueError(
                f"{path}: missing TP{rank} prefill proof or decode replay dump; check both probe env variables, graph coverage and exclusive access"
            )
        if slices.read(pre) != {
            "prefix_hash": digest(history[:-1]),
            "position": pos,
            "forced": token,
        }:
            raise ValueError(f"{pre}: wrong prefill")
        data = torch.load(pt, weights_only=True, map_location="cpu")
        expected = {
            "mode": "DECODE",
            "graph_replay": True,
            "tp": rank,
            "layers": LAYERS,
            "position": pos,
            "token": token,
            "seq_len": pos + 1,
        }
        if any(data.get(k) != v for k, v in expected.items()) or data["graph_bs"] < 1:
            raise ValueError(f"{pt}: wrong graph inputs, mode, rank or layer count")
        if rank == 0:
            missing = [
                f"L{i}_{s}"
                for i in range(LAYERS)
                for s in BOUNDARIES
                if f"L{i}_{s}" not in data["matrices"]
            ]
            if missing:
                raise ValueError(f"{pt}: missing layer boundaries {missing}")
        ranks.append(data)
    if len({(d["graph_bs"], d["attention_variant"]) for d in ranks}) != 1:
        raise ValueError("graph bucket differs across ranks")
    return ranks, info, emitted


def capture(args, ids, work, lengths=LENGTHS):
    base = args.url.rstrip("/")
    with urlopen(base + "/server_info", timeout=30) as resp:
        info = json.load(resp)
    service(info, args.label)
    for n in lengths:
        mark = work / f"{args.label}-{n}.path"
        if mark.exists():
            old = Path(mark.read_text().strip())
            _, saved, _ = verify(old, args.label, ids[:n])
            if saved["model_path"] != info["model_path"]:
                raise ValueError(f"different service for {mark}")
            print("REUSE", old)
            continue
        rid = f"lcdecode-{args.label}-{uuid.uuid4().hex[:12]}"
        path = slices.ROOT / rid
        path.mkdir(parents=True)
        body = {
            "rid": rid,
            "cache_salt": rid,
            "input_ids": ids[: n - 1],
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 2,
                "ignore_eos": True,
            },
        }
        for name, value in (
            ("request", body),
            ("server", info),
            ("target", {"token": ids[n - 1]}),
        ):
            (path / f"{name}.json").write_text(json.dumps(value))
        print(f"REQUEST position={n - 1} token={ids[n - 1]} {path}", flush=True)
        req = Request(
            base + "/generate",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=args.timeout) as resp:
            (path / "response.json").write_bytes(resp.read())
        deadline = time.monotonic() + 10
        while (
            len(list(path.glob("decode_TP*.pt"))) < TP and time.monotonic() < deadline
        ):
            time.sleep(0.1)
        ranks, _, emitted = verify(path, args.label, ids[:n])
        publish(mark, str(path) + "\n")
        print(
            f"VERIFIED DECODE graph_bs={ranks[0]['graph_bs']} ranks={len(ranks)} "
            f"position={n - 1} seq_len={n} input_id={emitted[0]} next_id={emitted[1]}",
            flush=True,
        )


def compare_stage(key, a, b, ma, mb):
    if a.shape != b.shape:
        return {"status": "layout_mismatch"}
    if key.endswith(("route_ids", "dispatch_ids")):
        return {
            "equal_order": torch.equal(a, b),
            "equal_set": set(a.tolist()) == set(b.tolist()),
        }
    if key.endswith("dispatch_weights"):
        return {"status": "see_pre_mask_route_weights"}
    if key.endswith("route_weights"):
        ids_key = key.replace("route_weights", "route_ids")
        ia, ib = ma[ids_key], mb[ids_key]
        i, j = ((ia[:, None] == ib[None, :]) & (ia[:, None] >= 0)).nonzero(
            as_tuple=True
        )
        a, b = a[i], b[j]
    if (
        not a.is_floating_point()
        or not b.is_floating_point()
        or min(a.element_size(), b.element_size()) == 1
    ):
        return {"status": "encoded_values"}
    return slices.metrics(a, b)


def compare(ids, work):
    report = []
    for n in LENGTHS:
        sides = [
            verify(Path((work / f"{q}-{n}.path").read_text().strip()), q, ids[:n])
            for q in ("int8", "fp8")
        ]
        (a, sa, oa), (b, sb, ob) = sides
        for field in (
            "moe_ascend_ops_config",
            "kv_cache_dtype",
            "dtype",
            "attention_backend",
            "enable_attn_tp_input_scattered",
            "chunked_prefill_size",
            "disable_overlap_schedule",
        ):
            if sa.get(field) != sb.get(field):
                raise ValueError(f"deployment mismatch: {field}")
        if a[0]["graph_bs"] != b[0]["graph_bs"]:
            raise ValueError("different replay graph batch sizes")
        if a[0]["attention_variant"] != b[0]["attention_variant"]:
            raise ValueError("different replay attention variants")
        print(
            f"DECODE position={n - 1} input={ids[n - 1]} graph_bs={a[0]['graph_bs']} next_id INT8={oa[1]} FP8={ob[1]}"
        )
        for rank, (left, right) in enumerate(zip(a, b, strict=True)):
            ma, mb = left["matrices"], right["matrices"]
            for key in sorted(ma.keys() | mb.keys()):
                if key not in ma or key not in mb:
                    values = {"status": "only_int8" if key in ma else "only_fp8"}
                elif left["shapes"][key] != right["shapes"][key]:
                    values = {
                        "status": "layout_mismatch",
                        "int8_shape": left["shapes"][key],
                        "fp8_shape": right["shapes"][key],
                    }
                else:
                    values = compare_stage(key, ma[key], mb[key], ma, mb)
                report.append(
                    dict(position=n - 1, token=ids[n - 1], tp=rank, node=key, **values)
                )
                if key.endswith("layer.output") or values.get("nonfinite"):
                    print(f"  {key} TP{rank}", json.dumps(values, allow_nan=False))
    target = work / "decode_comparison.jsonl"
    publish(target, "".join(json.dumps(r, allow_nan=False) + "\n" for r in report))
    print("REPORT", target)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--work",
        required=True,
        type=Path,
        help="existing directory containing prefix.json",
    )
    sub = cli.add_subparsers(dest="cmd", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("label", choices=("int8", "fp8"))
    cap.add_argument("--url", default="http://127.0.0.1:10086")
    cap.add_argument("--timeout", default=3600, type=int)
    sub.add_parser("compare")
    args = cli.parse_args()
    ids = fixed(args.work)
    work = args.work / "fixed_decode"
    work.mkdir(exist_ok=True)
    if args.cmd == "capture":
        capture(args, ids, work)
    else:
        compare(ids, work)


if __name__ == "__main__":
    main()
