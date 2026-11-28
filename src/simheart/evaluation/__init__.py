"""Evaluation measures.

Names are loaded on first use, so importing :mod:`simheart.evaluation.waves` alone (in a
worker process) doesn't load PyTorch through the other modules.
"""

from importlib import import_module

_WHERE = {
    "discriminative_score": "fidelity",
    "high_frequency_fraction": "metrics",
    "mean_pairwise_distance": "metrics",
    "mmd_rbf": "metrics",
    "near_copy_rate": "metrics",
    "nearest_distances": "metrics",
    "wave_intervals": "waves",
}

__all__ = sorted(_WHERE)


def __getattr__(name: str):
    if name not in _WHERE:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_WHERE[name]}"), name)
    globals()[name] = value  # later lookups skip this function
    return value
