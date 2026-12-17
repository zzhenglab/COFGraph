"""CSV command-line interface to COFGraph."""

import argparse
import csv
import os
import sys
from pathlib import Path

from . import __version__


def parser():
    p = argparse.ArgumentParser(
        prog="cofgraph",
        description="Learn COF properties from molecular building units and a periodic net.",
    )
    p.add_argument("--version", action="version", version=__version__)
    modes = p.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("screen", "Estimate geometric and gas properties with the supplied models"),
        ("compare", "Compare sql and kgm using an optional indexed in-plane spacing"),
        ("embed", "Export one vector per COF for downstream fitting"),
        ("train", "Fit a user-defined scalar property"),
        ("predict", "Apply a trained scalar property model"),
        ("inspect", "Check inputs and list reacted sites and periodic descriptors"),
        ("check", "Report unresolved IDs and missing topology row by row"),
    ):
        sub = modes.add_parser(name, help=help_text)
        sub.add_argument("csv", type=Path, help="UTF-8 table with molecular recipes or COFex IDs")
        sub.add_argument("--catalog", type=Path, help="Local structure CSV or COFGraph COFex index")
        sub.add_argument("--out", type=Path, required=True, help="New output file")
        if name not in ("inspect", "check"):
            sub.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
            sub.add_argument("--threads", type=int, default=1, help="CPU tensor threads")
        if name == "predict":
            sub.add_argument("--model", type=Path, required=True)
        if name == "embed":
            sub.add_argument("--seed", type=int, choices=(17, 47), default=17)
            sub.add_argument("--readout", choices=("spatial", "embedding", "molecular", "reticular", "auxiliary"), default="spatial")
        if name == "train":
            sub.add_argument("--target", required=True, help="Name of the numeric label column")
            sub.add_argument(
                "--mode", choices=("frozen", "head", "partial", "full", "scratch"), default="frozen"
            )
            sub.add_argument(
                "--readout",
                choices=("spatial", "embedding", "aperture", "auxiliary"),
                default="spatial",
                help="Use aperture only for pore diameters in angstrom",
            )
            sub.add_argument("--epochs", type=int)
            sub.add_argument("--batch-size", type=int, default=512)
            sub.add_argument("--ensemble", type=int, choices=(1, 2, 3), help="Up to 3 for auxiliary, 2 otherwise")
            sub.add_argument(
                "--calibration",
                type=float,
                default=0.0,
                help="Fraction of independent groups to withhold for interval calibration",
            )
            sub.add_argument("--group", help="Additional grouping column, e.g. DOI")
            sub.add_argument("--split-seed", type=int, default=17)
    return p


def inspect(recipe):
    a, b, net = recipe.build()
    x = net.layer.descriptors(a.geometry, b.geometry)
    return dict(
        resolved_a=a.smiles,
        resolved_b=b.smiles,
        resolved_linkage=recipe.linkage,
        resolved_net=net.layer.net,
        product_a=a.fragment,
        product_b=b.fragment,
        sites_a=a.sites,
        sites_b=b.sites,
        anchor_atoms_a=" ".join(map(str, a.anchors)),
        anchor_atoms_b=" ".join(map(str, b.anchors)),
        joins_per_cell=len(net.edges),
        graph_span=x[0],
        mass_Da_per_vertex=x[1],
        ideal_area_factor=x[2],
        ideal_width_factor=x[3],
        model_notes=recipe.notes(),
    )


def write(path, records, output):
    if len(output) != len(records):
        raise ValueError("Output length differs from input length")
    existing = list(records[0])
    aliases = {}
    for k in output[0]:
        tag = k
        while tag in existing or tag in aliases.values():
            tag = "cofgraph_" + tag
        aliases[k] = tag
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=existing + list(aliases.values()))
        writer.writeheader()
        for src, result in zip(records, output, strict=True):
            writer.writerow({**src, **{aliases[k]: v for k, v in result.items()}})


def run(args):
    from .data import Table

    if args.out.exists():
        raise ValueError(f"Output exists. Choose a new name for {args.out}")
    if args.command == "check":
        from .review import review

        raw, output = review(args.csv, args.catalog)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write(args.out, raw, output)
        ready = sum(x["resolution"] == "ready" for x in output)
        print(f"{ready} of {len(output)} rows are ready for graph construction. Review {args.out}")
        return
    if args.command == "compare":
        from .spacing import read_candidates

        table = read_candidates(args.csv, args.catalog)
    else:
        table = Table.read(args.csv, args.catalog)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "inspect":
        rows = [inspect(r) for r in table.recipes]
    else:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch

        from . import learning, prediction

        if args.threads < 1:
            raise ValueError("Specify a positive thread count")
        torch.set_num_threads(args.threads)
        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Use --device cpu")
        torch.use_deterministic_algorithms(True)
        if args.command == "train":
            fit = learning.train(
                table,
                args.target,
                args.mode,
                args.readout,
                device,
                ensemble=args.ensemble,
                epochs=args.epochs,
                batch_size=args.batch_size,
                calibration=args.calibration,
                group=args.group,
                seed=args.split_seed,
            )
            learning.save(fit, args.out)
            print(
                f"Trained {args.target} using {fit['n_train']} rows and {fit['n_groups']} groups. "
                f"Reserved {fit['n_cal_groups']} calibration groups. Saved {args.out}"
            )
            return
        if args.command == "predict":
            rows = learning.predict(table, learning.load(args.model), device)
        elif args.command == "compare":
            from .spacing import compare

            rows = compare(table, device)
        elif args.command == "screen":
            rows = prediction.screen(table, device)
        else:
            x = prediction.embedding(table, args.seed, device, args.readout)
            if args.readout == "auxiliary":
                from .auxiliary import AUX_COLUMNS

                names = AUX_COLUMNS
            elif args.readout in ("molecular", "reticular"):
                names = [f"{r}_{i:03d}" for r in ("a", "b") for i in range(x.shape[1] // 2)]
            else:
                names = [f"x{i:03d}" for i in range(x.shape[1])]
            rows = [dict(zip(names, map(float, row), strict=True)) for row in x]
    write(args.out, table.rows, rows)
    flagged = sum(bool(x.get("model_notes")) for x in rows)
    print(f"Saved {len(table)} rows to {args.out}")
    if flagged:
        print(
            f"Review model_notes for {flagged} rows with applicability or physical consistency warnings."
        )


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        run(args)
    except (ValueError, OSError, RuntimeError, csv.Error) as err:
        print(f"cofgraph: {err}", file=sys.stderr)
        return 2
    return 0
