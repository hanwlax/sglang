"""Screen aligned LongCat EXTEND slices on CPU; INT8 is the reference."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from activation_slices import comparison_rows


def assess(row, rtol, peak_rtol, atol):
    """Return reasons, severity for ranking, and numerical coverage."""
    if "status" in row:
        return [], 0.0, row["status"]
    if "equal_id_sets" in row:
        return [], 0.0, "id_comparison"
    if row["elements"] == 0:
        return [], 0.0, "no_matched_elements"
    flags = []
    if row["nonfinite"]:
        flags.append("NONFINITE")
    if "base_rms" not in row:
        return flags, math.inf, "no_finite_pairs"
    if row["node"].endswith("_scale"):
        # Quantizers can give scales different meanings across implementations.
        return flags, math.inf if flags else 0.0, "quantization_scale"
    score = 0.0
    for name, error, rel in (
        ("RMS", row["rms_error"], rtol),
        ("PEAK", row["max_abs"], peak_rtol),
    ):
        limit = atol + rel * row["base_rms"]
        if error > limit:
            flags.append(name)
            score = max(score, error / limit if limit else math.inf)
    return flags, math.inf if "NONFINITE" in flags else score, "numeric"


def fmt(number):
    return "n/a" if number is None else f"{number:.5g}"


def detail(row):
    return (
        f"{row['node']} TP{row['tp']} rows={row['common_rows']} "
        f"flags={','.join(row['flags']) or '-'} base_rms={fmt(row.get('base_rms'))} "
        f"err_rms={fmt(row.get('rms_error'))} rel_L2={fmt(row.get('relative_l2'))} "
        f"max_abs={fmt(row.get('max_abs'))} "
        f"INT8@max={fmt(row.get('int8_at_max'))} FP8@max={fmt(row.get('fp8_at_max'))} "
        f"nonfinite={row['nonfinite']}/{row['elements']}"
    )


def screen(args):
    target = args.fp8 / "prefill_screen.jsonl"
    coverage = Counter()
    # Keep one representative TP per logical node for terminal output.
    flagged = defaultdict(dict)
    outputs = {}
    routes = {}
    layers = set()
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=target.parent,
        prefix=".prefill_screen-",
        delete=False,
    ) as sink:
        tmp = Path(sink.name)
        try:
            for row in comparison_rows(args.int8, args.fp8):
                layer = int(re.fullmatch(r"L(\d+)_.*", row["node"])[1])
                layers.add(layer)
                flags, severity, kind = assess(
                    row, args.rtol, args.peak_rtol, args.atol
                )
                coverage[kind] += 1
                row.update(flags=flags, comparison_kind=kind)
                if kind == "numeric":
                    row.update(
                        rms_limit=args.atol + args.rtol * row["base_rms"],
                        peak_limit=args.atol + args.peak_rtol * row["base_rms"],
                    )
                sink.write(json.dumps(row, allow_nan=False) + "\n")
                node = row["node"]
                if flags:
                    previous = flagged[layer].get(node)
                    if previous is None or severity > previous[0]:
                        flagged[layer][node] = severity, row
                if node.endswith("_layer.output") and "elements" in row:
                    # Prefer nonfinite or threshold breaches, then relative L2.
                    order = (
                        bool(row["nonfinite"]),
                        severity,
                        row.get("relative_l2") or 0,
                    )
                    if layer not in outputs or order > outputs[layer][0]:
                        outputs[layer] = order, row
                if node.endswith("_moe.route_ids") and kind == "id_comparison":
                    changed = row["common_rows"] - row["equal_id_sets"]
                    ordered = row["common_rows"] - row["equal_rows"]
                    order = (changed / row["common_rows"], ordered / row["common_rows"])
                    if layer not in routes or order > routes[layer][0]:
                        routes[layer] = (
                            order,
                            (changed, ordered, row["common_rows"], row["tp"]),
                        )
            if not layers:
                raise ValueError("No comparisons produced")
        except BaseException:
            sink.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(target)
    print(
        f"INT8 reference | RMS limit={args.atol:g} + {args.rtol:g} * base_rms "
        f"| peak limit={args.atol:g} + {args.peak_rtol:g} * base_rms"
    )
    for layer in sorted(layers):
        if layer in outputs:
            print("LAYER", detail(outputs[layer][1]))
        else:
            print(f"LAYER L{layer} output unavailable")
        if layer in routes:
            changed, ordered, count, tp = routes[layer][1]
            print(
                f"  ROUTE TP{tp} changed_sets={changed}/{count} "
                f"changed_order_or_set={ordered}/{count}"
            )
    hits = sorted(layer for layer in layers if flagged[layer])
    print("FIRST_FLAGGED_BLOCK", hits[0] if hits else "none")
    if hits:
        print("TOP_IN_FIRST_FLAGGED_BLOCK")
        for _, row in sorted(flagged[hits[0]].values(), key=lambda item: -item[0])[
            : args.top
        ]:
            print(" ", detail(row))
    print(
        "FLAGGED_NODES_BY_BLOCK",
        {layer: len(flagged[layer]) for layer in sorted(layers)},
    )
    print("COVERAGE_BY_TP_NODE", dict(sorted(coverage.items())))
    print("REPORT", target)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("int8", type=Path)
    cli.add_argument("fp8", type=Path)
    cli.add_argument(
        "--rtol", type=float, default=0.10, help="RMS error / reference scale"
    )
    cli.add_argument(
        "--peak-rtol", type=float, default=1.0, help="peak error / reference RMS"
    )
    cli.add_argument(
        "--atol", type=float, default=1e-5, help="additive floor for both checks"
    )
    cli.add_argument("--top", type=int, default=8)
    args = cli.parse_args()
    if args.top < 1 or any(
        not math.isfinite(x) or x < 0 for x in (args.rtol, args.peak_rtol, args.atol)
    ):
        cli.error("need finite nonnegative tolerances and --top >= 1")
    screen(args)


if __name__ == "__main__":
    main()
