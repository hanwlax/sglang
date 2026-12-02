"""Full-row L2 dense1 response to the single-token L0 prefill intervention."""

import activation_slices as slices
import torch
from gpqa_route_detail import rms
from gpqa_router_upstream import compare, projection


def operand(path, stage, pos, sha):
    rows = []
    for tp in range(8):
        key = f"L2_{stage}"
        file = slices.matrix_path(path, key + ".wide", tp)
        if not file.is_file():
            raise ValueError(
                f"{file}: missing wide probe; restart the updated l0_order service"
            )
        record = torch.load(file, map_location="cpu", weights_only=True)
        x = record["tensor"]
        if (
            record["mode"] != "EXTEND"
            or record["identity"]["input_hash"] != sha
            or record["rows"] != [pos]
            or x.ndim != 2
            or x.shape[0] != 1
            or record["shape"] != [pos + 1, x.shape[1]]
            or x.dtype != torch.bfloat16
            or not torch.isfinite(x).all()
        ):
            raise ValueError(f"{file}: invalid full BF16 target row")
        sample = torch.load(
            slices.matrix_path(path, key, tp), map_location="cpu", weights_only=True
        )
        if not torch.equal(x[0, :30], sample["tensor"][sample["rows"].index(pos)]):
            raise ValueError(f"{file}: sample differs from the wide row")
        rows.append(x[0])
    return torch.stack(rows).double()


def dense_report(paths, pos, sha):
    states = {}
    for stage in (
        "dense1.input",
        "mlps.1.gate_up_proj",
        "mlps.1.act_fn",
        "mlps.1.down_proj",
    ):
        p, control, m = [operand(path, stage, pos, sha) for path in paths]
        if not torch.equal(p, control) or p.shape != m.shape:
            raise ValueError(f"{stage}: failed wide no-op or shape comparison")
        states[stage] = (p, m)
    xs = states["dense1.input"]
    ys = states["mlps.1.down_proj"]
    if any(
        x.shape != (8, 8192) or not torch.equal(x, x[:1].expand_as(x)) for x in xs
    ) or ys[0].shape != (8, 8192):
        raise ValueError("unexpected dense input replicas or down partial width")
    acts = states["mlps.1.act_fn"]
    gu = states["mlps.1.gate_up_proj"]
    if gu[0].shape[-1] != 2 * acts[0].shape[-1]:
        raise ValueError("gate/up and activation widths disagree")
    (g0, u0), (g1, u1) = [x.chunk(2, dim=-1) for x in gu]
    s0, s1 = (torch.nn.functional.silu(g) for g in (g0, g1))
    a0, a1 = acts
    err0, err1 = a0 - s0 * u0, a1 - s1 * u1
    terms = {
        "gate": ((s1 - s0) * (u1 + u0) / 2).flatten(),
        "up": ((u1 - u0) * (s0 + s1) / 2).flatten(),
        "live_minus_reference": (err1 - err0).flatten(),
    }
    endpoints = {
        "input": (xs[0][0], xs[1][0]),
        "gate": (g0, g1),
        "up": (u0, u1),
        "activation": acts,
        "down_partials": ys,
    }
    return {
        "position": pos,
        "tp": 8,
        "local_act_width": a0.shape[-1],
        "stages": {name: compare(*pair) for name, pair in endpoints.items()},
        "activation_reference_error_rms": [rms(err0), rms(err1)],
        "along_activation_shift": projection(terms, (a1 - a0).flatten()),
    }
