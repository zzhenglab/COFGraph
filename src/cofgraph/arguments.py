"""Command-line options and examples. Parsing never imports a numerical backend."""

import argparse
from pathlib import Path

from . import __version__

COMMANDS = {
    "demo": ("Try a complete offline example", "--check"),
    "check": ("Review every input row before modeling", "examples/query.csv --strict"),
    "screen": ("Estimate properties with the bundled models", "examples/query.csv"),
    "train": (
        "Fit a scalar property to your own labels",
        "examples/nitrogen.csv --target nitrogen_wt_pct -o outputs/nitrogen.pt",
    ),
    "predict": (
        "Apply a saved scalar model",
        "examples/query.csv --model outputs/nitrogen.pt",
    ),
    "evaluate": (
        "Measure error on held-out groups of precursor pairs",
        "examples/nitrogen.csv --target nitrogen_wt_pct --test-size 0.2",
    ),
    "inspect": ("List reaction sites and periodic descriptors", "examples/query.csv"),
    "compare": ("Compare sql and kgm with optional indexed spacings", "examples/two_nets.csv"),
    "embed": ("Export feature vectors for downstream use", "examples/query.csv --readout molecular"),
}


def _inputs(sub, command):
    paths = sub.add_mutually_exclusive_group(required=True)
    paths.add_argument("csv", nargs="?", type=Path, help="UTF-8 CSV of molecular recipes or COFex IDs")
    paths.add_argument("-i", "--data-path", type=Path, help="Alternative to the positional CSV path")
    sub.add_argument("--catalog", type=Path, help="Local structure CSV or COFGraph COFex index")
    fields = sub.add_argument_group("custom headers", "Use exact header names, including case.")
    fields.add_argument(
        "--smiles-columns", metavar=("A", "B"), nargs=2, help="Two precursor SMILES columns"
    )
    headers = {"linkage": "linkage", "topology": "topology", "id": "cofex_id", "doi": "doi"}
    if command == "compare":
        headers.update(spacing="d_A", hkl="hkl")
    for flag, header in headers.items():
        fields.add_argument(
            f"--{flag}-column", dest=f"column_{header}", metavar="NAME",
            help=f"Read {header} from this column",
        )


def column_map(args):
    mapping = {
        k.removeprefix("column_"): v
        for k, v in vars(args).items() if k.startswith("column_") and v is not None
    }
    if args.smiles_columns:
        mapping["smiles_a"], mapping["smiles_b"] = args.smiles_columns
    return mapping


def _fitting(sub, command):
    sub.add_argument("-t", "--target", required=command != "check", help="Numeric label column")
    sub.add_argument("--group", help="Extra grouping column, for example doi")
    if command == "check":
        sub.add_argument("--strict", action="store_true", help="Exit 3 after reporting any unready rows")
        return
    group = sub.add_argument_group("fitting")
    group.add_argument(
        "--mode", choices=("frozen", "head", "partial", "full", "scratch"), default="frozen",
        help="Ridge on fixed features (default), fine-tuning, or training from scratch",
    )
    group.add_argument(
        "--readout", choices=("spatial", "embedding", "aperture", "auxiliary"), default="spatial",
        help="Default spatial. Use aperture only for pore diameters in angstrom",
    )
    group.add_argument("--epochs", type=int, help="Training passes for neural modes")
    group.add_argument("--batch-size", type=int, default=512, help="Neural minibatch size (512)")
    group.add_argument(
        "--ensemble", type=int, choices=(1, 2, 3), help="Members (default 3 for auxiliary, 2 otherwise)"
    )
    group.add_argument("--split-seed", type=int, default=17, help="Group sampling seed (17)")
    if command == "train":
        group.add_argument(
            "--calibration", type=float, default=0.0,
            help="Fraction of groups for 90%% interval calibration (default 0, minimum 9 held groups)",
        )
    else:
        group.add_argument(
            "--test-size", type=float, default=0.2, help="Fraction of groups to hold out (0.2)"
        )


def parser():
    p = argparse.ArgumentParser(
        prog="cofgraph",
        description="Predict layered COF properties from two precursors, their linkage and a net.",
        epilog="Start with 'cofgraph demo --check'. Use 'cofgraph COMMAND --help' for examples.",
    )
    p.add_argument("-v", "--version", action="version", version=__version__)
    commands = p.add_subparsers(title="commands", dest="command", required=True, metavar="COMMAND")
    for name, (summary, example) in COMMANDS.items():
        sub = commands.add_parser(
            name, help=summary, description=summary + ".", allow_abbrev=False,
            epilog=f"Example: cofgraph {name} {example}",
        )
        if name == "demo":
            sub.add_argument("--check", action="store_true", help="Verify expected numerical results")
            output_help = "New directory (default outputs/demo)"
        else:
            _inputs(sub, name)
            suffix = "pt" if name == "train" else "csv"
            output_help = f"New file (default outputs/<input>_{name}.{suffix})"
        sub.add_argument("-o", "--out", "--output", type=Path, help=output_help)
        sub.add_argument("--json", action="store_true", help="Print a machine-readable summary")
        if name not in ("check", "inspect", "demo"):
            sub.add_argument(
                "--device", choices=("cpu", "cuda", "auto"), default="cpu", help="Compute device (cpu)"
            )
            sub.add_argument("--threads", type=int, default=1, help="CPU tensor threads (1)")
        if name in ("train", "evaluate", "check"):
            _fitting(sub, name)
        elif name == "predict":
            sub.add_argument(
                "-m", "--model", "--model-path", type=Path, required=True,
                help="Trusted .pt file produced by train",
            )
        elif name == "embed":
            sub.add_argument(
                "--seed", type=int, choices=(17, 47, 89), default=17,
                help="Encoder seed (17). Seed 89 requires auxiliary",
            )
            sub.add_argument(
                "--readout", choices=("spatial", "embedding", "molecular", "reticular", "auxiliary"),
                default="spatial", help="Feature representation (spatial)",
            )
        elif name == "screen":
            sub.add_argument("--no-spread", action="store_true", help="Omit seed standard deviations")
            sub.add_argument(
                "--properties", nargs="+", metavar="COLUMN",
                help="Limit estimates to named columns, e.g. pld_A lcd_A",
            )
    return p
