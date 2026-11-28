"""The released example set: complete, the right shape, and every beat labelled synthetic."""

import csv
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
FILES = [(m, c) for m in ("simulator", "dcgan", "simdcgan") for c in ("S", "V", "F")]


@pytest.mark.parametrize(("method", "beat_type"), FILES)
def test_example_file(method, beat_type):
    with open(EXAMPLES / f"synthetic_{method}_{beat_type}.csv") as f:
        rows = list(csv.reader(f))
    header, data = rows[0], rows[1:]
    assert header[:4] == ["synthetic", "source", "class", "seed"]
    assert len(header) == 4 + 216
    assert len(data) == 20
    assert all(r[0] == "true" and r[1] == method and r[2] == beat_type for r in data)
    beats = np.array([r[4:] for r in data], dtype=float)
    assert np.isfinite(beats).all()
    assert beats.min() >= -0.02 and beats.max() <= 0.05  # the simulator range, per-beat scaled
