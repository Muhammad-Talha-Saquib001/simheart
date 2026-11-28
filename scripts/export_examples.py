"""Write a small, labelled example set of synthetic beats to examples/ (tracked by Git).

Run from the repository root, after reproduce_results.py (needs the synthetic sets):

    .venv/bin/python scripts/export_examples.py [--n 20]

Reads:  data/synthetic/<method>/<class>_s<seed>.npz, outputs/tables/generator_eval_per_seed.csv
Writes: examples/synthetic_<method>_<class>.csv (one per method and class)

The proposal (section 12) releases code and small example sets, not large synthetic
datasets, and labels every synthetic beat. Each row says ``synthetic=true`` and where it
came from. GAN beats come from the default UI seed of each model and class (lowest
validation MMD, as in the model bundle); simulator beats from seed 0.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from simheart.data.synthetic import METHODS, synthetic_path
from simheart.reporting import default_seeds

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("S", "V", "F")
LENGTH = 216


def example_rows(beats: np.ndarray, method: str, beat_type: str, seed: int) -> list[list[str]]:
    return [["true", method, beat_type, str(seed), *(f"{v:.6g}" for v in beat)] for beat in beats]


def header() -> list[str]:
    return ["synthetic", "source", "class", "seed", *(f"s{i:03d}" for i in range(LENGTH))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=20, help="beats per method and class")
    parser.add_argument("--out", type=Path, default=ROOT / "examples")
    args = parser.parse_args()

    with open(ROOT / "outputs" / "tables" / "generator_eval_per_seed.csv") as f:
        seeds = default_seeds(list(csv.DictReader(f)))
    args.out.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        for beat_type in CLASSES:
            seed = seeds.get((method, beat_type), 0)
            data = np.load(synthetic_path(ROOT / "data" / "synthetic", method, beat_type, seed))
            beats = data["X"][: args.n]
            path = args.out / f"synthetic_{method}_{beat_type}.csv"
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(header())
                writer.writerows(example_rows(beats, method, beat_type, seed))
            print(f"{path.relative_to(ROOT)}: {len(beats)} beats, seed {seed}")


if __name__ == "__main__":
    main()
