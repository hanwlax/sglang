"""Attribute the fixed L1 dense1 input delta using captured RMSNorm endpoints."""

import argparse
import json
import uuid
from pathlib import Path

import activation_slices as slices
import gpqa_fixed_decode as decode
import torch
from gpqa_long_prefill import digest, fixed, publish
from gpqa_route_detail import checked, pre_row, rms
from gpqa_router_upstream import projection

BOUNDARIES = (
    "L1_layer.input",
    "L1_moe.input.residual",
    "L1_attn1.input.residual",
    "L1_dense1.input.residual",
    "L1_dense1.input",
)
NAMES = ("entering_L1", "across_attn0", "across_dense0", "across_attn1")


def endpoint(rows, weight, eps):
    entering, before_dense0, before_attn1, residual, _ = rows
    inv = torch.rsqrt(residual.square().mean() + eps)
    ref = weight * inv * residual
    return (
        (
            entering,
            before_dense0 - entering,
            before_attn1 - before_dense0,
            residual - before_attn1,
        ),
        inv,
        ref,
    )


def analyze(p, d, weight, eps):
    left, sp, refp = endpoint(p, weight, eps)
    right, sd, refd = endpoint(d, weight, eps)
    observed = d[-1] - p[-1]
    # Symmetric product difference for gamma * inv_rms * residual.
    # The scalar change depends on the entire row and is kept as its own term.
    terms = {
        k: weight * ((sp + sd) / 2) * (y - x)
        for k, x, y in zip(NAMES, left, right, strict=True)
    }
    terms["inv_rms_change"] = weight * ((p[-2] + d[-2]) / 2) * (sd - sp)
    terms["live_minus_reference_delta"] = observed - (refd - refp)
    return {
        "width": weight.numel(),
        "live_delta_rms": rms(observed),
        "residual_delta_rms": rms(d[-2] - p[-2]),
        "prefill_reference_error_rms": rms(p[-1] - refp),
        "decode_reference_error_rms": rms(d[-1] - refd),
        "prefill_inv_rms": float(sp),
        "decode_inv_rms": float(sd),
        "terms": projection(terms, observed),
        "closure_rms": rms(sum(terms.values()) - observed),
    }


def report(work, run, gate_run):
    ids = fixed(work)
    sha = digest(ids)
    pre = Path((run / "prefill.path").read_text().strip())
    dec = Path((run / "fp8-4096.path").read_text().strip())
    ranks, info, _ = decode.verify(dec, "fp8", ids)
    rank = ranks[0]
    if (len(ids), ids[-1], rank["graph_bs"]) != (4096, 444, 8) or slices.read(
        pre / "request.json"
    )["input_ids"] != ids:
        raise ValueError("wrong history or graph bucket")
    if slices.read(pre / "server.json")["model_path"] != info["model_path"]:
        raise ValueError("different checkpoints")
    pn = torch.load(pre / "dense1_norm.pt", map_location="cpu", weights_only=True)
    dn = rank["dense1_norm"]
    weight = checked(pn["weight"]).double()
    eps = pn["eps"]
    if (
        weight.shape != (8192,)
        or pn["input_hash"] != sha
        or pn["pid"] != dn["pid"]
        or eps != dn["eps"]
        or not eps > 0
        or not torch.equal(pn["weight"], dn["weight"])
    ):
        raise ValueError("invalid norm parameters, worker or prefill identity")
    p, d = [], []
    for key in BOUNDARIES:
        for values, get in (
            (p, lambda k: pre_row(pre, k, len(ids) - 1, sha)),
            (d, rank["matrices"].__getitem__),
        ):
            wide = checked(get(key + ".wide"))
            if wide.shape != weight.shape or not torch.equal(wide[:30], get(key)):
                raise ValueError(f"misaligned full-width row at {key}")
            values.append(wide.double())
    result = analyze(p, d, weight, eps)
    if gate_run:
        old = slices.read(gate_run / "dense1_match.json")
        if old["prefix_sha256"] != sha or old["model"] != info["model_path"]:
            raise ValueError("gate capture has different checkpoint or history")
        old_pre = torch.load(
            Path(old["prefill"]["natural"]) / "gate_up_proj.pt",
            map_location="cpu",
            weights_only=True,
        )
        old_dec = torch.load(
            Path(old["decode"]) / "decode_TP0.pt", map_location="cpu", weights_only=True
        )
        if old_pre["input_hash"] != sha or (
            old_dec["position"],
            old_dec["token"],
            old_dec["graph_bs"],
        ) != (4095, 444, 8):
            raise ValueError("wrong gate endpoints")
        result["prior_gate_input_error_rms"] = {}
        for label, current, original in (
            ("prefill", p[-1], old_pre["input"]),
            ("decode", d[-1], old_dec["gate_up_proj"]["input"]),
        ):
            if original.shape != current.shape:
                raise ValueError("gate input width changed")
            result["prior_gate_input_error_rms"][label] = rms(
                current - original.double()
            )
        result["gate_run"] = str(gate_run)
    print("RESIDUAL", json.dumps(result, allow_nan=False))
    result.update(prefix_sha256=sha, prefill=str(pre), decode=str(dec), eps=eps)
    target = run / (
        "dense1_residual_vs_gate.json" if gate_run else "dense1_residual.json"
    )
    publish(target, json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("REPORT", target)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument(
        "--run", type=Path, help="reanalyze an existing residual capture offline"
    )
    cli.add_argument("--url", default="http://127.0.0.1:10086")
    cli.add_argument("--timeout", type=int, default=3600)
    cli.add_argument(
        "--gate-run",
        type=Path,
        help="verify the full dense1 inputs against the preceding upstream experiment",
    )
    args = cli.parse_args()
    if args.run:
        return report(args.work, args.run, args.gate_run)
    ids = fixed(args.work)
    if (len(ids), ids[-1]) != (4096, 444):
        raise ValueError("expected verified generic prefix")
    run = args.work / ("dense1_residual_" + uuid.uuid4().hex[:12])
    run.mkdir()
    print("RUN", run, flush=True)
    args.label, args.tp, args.tokens, args.ids = (
        "fp8",
        8,
        len(ids),
        args.work / "prefix.json",
    )
    pre = slices.capture(args)
    publish(run / "prefill.path", str(pre) + "\n")
    if not (pre / "dense1_norm.pt").is_file():
        raise ValueError(
            "restart the launcher with LONGCAT_CAPTURE_DENSE1_MATCH=residual"
        )
    decode.capture(args, ids, run, lengths=(len(ids),))
    report(args.work, run, args.gate_run)


if __name__ == "__main__":
    main()
