"""Learn properties of layered covalent organic frameworks from molecular precursors."""

from importlib import import_module

__version__ = "0.4.0"

_EXPORTS = {
    "Catalog": ("data", "Catalog"),
    "Table": ("data", "Table"),
    "check": ("review", "review"),
    "compare": ("spacing", "compare"),
    "read_candidates": ("spacing", "read_candidates"),
    "embed": ("prediction", "embedding"),
    "screen": ("prediction", "screen"),
    "train": ("learning", "train"),
    "evaluate": ("evaluation", "evaluate"),
    "predict": ("learning", "predict"),
    "load": ("learning", "load"),
    "save": ("learning", "save"),
    "write_csv": ("outputs", "write_csv"),
}
__all__ = list(_EXPORTS)


def __dir__():
    return sorted(set(globals()) | set(__all__))


def __getattr__(name):
    """Load dependencies on demand so help and table review work without importing PyTorch."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(f".{module}", __name__), attribute)
    globals()[name] = value
    return value
