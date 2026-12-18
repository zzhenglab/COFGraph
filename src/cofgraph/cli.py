"""Command handlers for the COFGraph public API."""

import csv
import json
import os
import sys
from pathlib import Path

from . import __version__
from .arguments import column_map, parser


def _device(request="cpu", threads=1):
    if threads < 1:
        raise ValueError("Specify a positive thread count")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "cpu"
    if request == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    return request


def _output_path(args):
    if args.out:
        path = args.out.expanduser()
    elif args.command == "demo":
        path = Path("outputs/demo")
    else:
        suffix = "pt" if args.command == "train" else "csv"
        path = Path("outputs") / f"{args.csv.stem}_{args.command}.{suffix}"
    if path.exists():
        raise ValueError(f"Output exists at {path}. Choose a new path with --out")
    return path


def _write(path, records, rows):
    from .outputs import write_csv

    names = write_csv(path, records, rows)
    return {
        "output": str(path),
        "rows": len(rows),
        "renamed": {k: v for k, v in names.items() if k != v},
        "flagged": sum(bool(r.get("model_notes") or r.get("review")) for r in rows),
    }


def _check(args, path, columns):
    from .review import review

    raw, rows = review(
        args.csv, args.catalog, columns=columns, target=args.target, group=args.group
    )
    ready = sum(r["resolution"] == "ready" for r in rows)
    return dict(_write(path, raw, rows), ready=ready, unready=len(rows) - ready)


def _fit(args, path, table, device):
    options = dict(
        mode=args.mode,
        readout=args.readout,
        device=device,
        ensemble=args.ensemble,
        epochs=args.epochs,
        batch_size=args.batch_size,
        group=args.group,
        seed=args.split_seed,
    )
    if args.command == "evaluate":
        from .evaluation import evaluate

        rows, metrics = evaluate(table, args.target, test_size=args.test_size, **options)
        return dict(_write(path, table.rows, rows), target=args.target, **metrics)

    from .learning import save, train

    fit = train(table, args.target, calibration=args.calibration, **options)
    save(fit, path)
    fields = (
        "target", "mode", "readout", "n_train", "n_groups",
        "n_cal", "n_cal_groups", "interval", "split_seed",
    )
    return dict(output=str(path), **{field: fit[field] for field in fields})


def _embeddings(args, table, device):
    from .prediction import embedding

    x = embedding(table, args.seed, device, args.readout)
    if args.readout == "auxiliary":
        from .auxiliary import AUX_COLUMNS

        names = AUX_COLUMNS
    elif args.readout in ("molecular", "reticular"):
        names = [f"{r}_{i:03d}" for r in ("a", "b") for i in range(x.shape[1] // 2)]
    else:
        names = [f"x{i:03d}" for i in range(x.shape[1])]
    return [dict(zip(names, map(float, row), strict=True)) for row in x]


def run(args):
    """Run a parsed command and return a machine-readable summary."""
    if args.command != "demo":
        args.csv = (args.csv or args.data_path).expanduser()
    path = _output_path(args)
    if args.command == "demo":
        _device()
        from .demo import run_demo

        return run_demo(path, check=args.check)

    columns = column_map(args)
    if args.command == "check":
        return _check(args, path, columns)

    from .data import Table
    from .spacing import read_candidates

    reader = read_candidates if args.command == "compare" else Table.read
    table = reader(args.csv, args.catalog, columns=columns)
    if args.command == "inspect":
        return _write(path, table.rows, [r.inspect() for r in table.recipes])

    device = _device(args.device, args.threads)
    if args.command in ("train", "evaluate"):
        return _fit(args, path, table, device)
    if args.command == "predict":
        from .learning import load, predict

        rows = predict(table, load(args.model.expanduser()), device)
    elif args.command == "compare":
        from .spacing import compare

        rows = compare(table, device)
    elif args.command == "screen":
        from .prediction import screen

        rows = screen(table, device, spread=not args.no_spread, properties=args.properties)
    else:
        rows = _embeddings(args, table, device)
    return _write(path, table.rows, rows)


def _print_summary(command, info):
    if command == "demo":
        print(f"Screened {info['n_query']} COFs and fitted {info['n_train']} formula labels.")
        print(f"{info['id']}  PLD {info['pld_A']:.2f} angstrom, nitrogen {info['prediction']:.2f} wt%")
        if info["checked"]:
            print("Reference checks passed.")
        print(f"Open {info['files']['screen']} and {info['files']['predictions']} for model notes.")
        return
    if command == "train":
        print(
            f"Trained {info['target']} on {info['n_train']} rows in {info['n_groups']} groups. "
            f"Reserved {info['n_cal_groups']} calibration groups. Saved {info['output']}"
        )
        return
    if command == "check":
        print(f"{info['ready']} of {info['rows']} rows ready. Review {info['output']}")
    else:
        if command == "evaluate":
            print(
                f"{info['target']} on {info['n_test']} test rows ({info['n_test_groups']} groups)  "
                f"MAE {info['mae']:.5g}  RMSE {info['rmse']:.5g}  "
                f"Training-mean baseline MAE {info['mean_baseline_mae']:.5g}"
            )
        print(f"Saved {info['rows']} rows to {info['output']}")
    if info["flagged"]:
        field = "review" if command == "check" else "model_notes"
        print(f"See the {info['renamed'].get(field, field)} column for {info['flagged']} flagged rows.")
    for name, actual in info["renamed"].items():
        print(f"Kept input column {name}. Results appear in {actual}.")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        info = run(args)
        blocked = args.command == "check" and args.strict and info["unready"] > 0
        if args.json:
            result = dict(command=args.command, version=__version__, ok=not blocked, **info)
            print(json.dumps(result, allow_nan=False))
        else:
            _print_summary(args.command, info)
        return 3 if blocked else 0
    except (ValueError, OSError, RuntimeError, csv.Error) as err:
        if args.json:
            print(json.dumps(dict(command=args.command, version=__version__, ok=False, error=str(err))))
        else:
            print(f"cofgraph: {err}", file=sys.stderr)
        return 2
