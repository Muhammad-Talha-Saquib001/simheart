"""Summarise the beat-timing study (Phase 18): real-only classifier with and without RR features.

Run from the repository root, after ``run_augmentation.py --rr``:

    .venv/bin/python scripts/summarize_rr.py

Each timing model (outputs/experiments/rr/) is paired by class and seed with the real-only
control of the main experiment (the ``augment|<class>|real|0.0|<seed>`` models). Reported:
DS2 AP, precision at the paper's recall and F1 (mean ± sd over seeds), and the paired
patient-bootstrap difference (timing minus control; 2,000 replicates of the test records, as
in bootstrap_results.py). The primary comparison is S AP (decision log §31).

Reads:  outputs/experiments/{results.jsonl, scores/}, outputs/experiments/rr/{results.jsonl,
        scores/}, data/processed/
Writes: outputs/tables/rr_timing.csv, outputs/figures/rr_timing.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from simheart.classification.bootstrap import bootstrap_metrics, interval  # noqa: E402
from simheart.classification.datasets import real_binary  # noqa: E402
from simheart.classification.metrics import PAPER_RECALL  # noqa: E402
from simheart.reporting import MAIN_SEEDS, mean_std, save_figure_atomic, write_csv_atomic  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "outputs" / "experiments"
TABLES, FIGURES = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures"
CLASSES = ["S", "V", "F"]
SOURCES = {"control": EXPERIMENTS, "timing": EXPERIMENTS / "rr"}


def control_rows(folder: Path, beat_type: str) -> list[dict]:
    rows = [json.loads(x) for x in (folder / "results.jsonl").read_text().splitlines()]
    keep = [
        r for r in rows
        if r["key"] == f"augment|{beat_type}|real|0.0|{r['seed']}" and r["seed"] in MAIN_SEEDS
    ]  # fmt: skip
    keep.sort(key=lambda r: r["seed"])
    if [r["seed"] for r in keep] != list(MAIN_SEEDS):
        raise SystemExit(f"{folder}: real-only {beat_type} models for seeds {MAIN_SEEDS} missing")
    return keep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    table = []
    for beat_type in CLASSES:
        _, labels, records = real_binary(ROOT / "data" / "processed", "test", beat_type)
        rows = {name: control_rows(folder, beat_type) for name, folder in SOURCES.items()}
        scores = {
            name: np.stack([
                np.load(SOURCES[name] / "scores" / f"{r['key'].replace('|', '_')}.npz")["test"]
                for r in rs
            ])
            for name, rs in rows.items()
        }  # fmt: skip
        points, samples = bootstrap_metrics(
            labels, scores, records, PAPER_RECALL[beat_type], args.n_boot, args.seed
        )
        for metric, key in [("ap", "ap_test"), ("p_at_r", "p_at_paper_recall_test")]:
            diff = interval(
                samples["timing"][metric] - samples["control"][metric],
                points["timing"][metric] - points["control"][metric],
            )
            c_mean, c_sd = mean_std(r[key] for r in rows["control"])
            t_mean, t_sd = mean_std(r[key] for r in rows["timing"])
            pairs = zip(rows["timing"], rows["control"], strict=True)
            per_seed = [t[key] - c[key] for t, c in pairs]
            table.append(
                {
                    "class": beat_type,
                    "metric": metric,
                    "control": c_mean,
                    "control_sd": c_sd,
                    "timing": t_mean,
                    "timing_sd": t_sd,
                    "diff": diff["point"],
                    "low": diff["low"],
                    "high": diff["high"],
                    "above_0": diff["above_0"],
                    "seeds_better": sum(d > 0 for d in per_seed),
                    "primary": beat_type == "S" and metric == "ap",
                    "n_boot": args.n_boot,
                }
            )
        f1 = {name: mean_std(r["f1_test"] for r in rs) for name, rs in rows.items()}
        table.append(
            {
                "class": beat_type,
                "metric": "f1",
                "control": f1["control"][0],
                "control_sd": f1["control"][1],
                "timing": f1["timing"][0],
                "timing_sd": f1["timing"][1],
                "diff": f1["timing"][0] - f1["control"][0],
                "low": np.nan,
                "high": np.nan,
                "above_0": np.nan,
                "seeds_better": sum(
                    t["f1_test"] > c["f1_test"]
                    for t, c in zip(rows["timing"], rows["control"], strict=True)
                ),
                "primary": False,
                "n_boot": 0,
            }
        )
        print(f"{beat_type}: done", flush=True)

    write_csv_atomic(TABLES / "rr_timing.csv", table)
    plot(table)
    for r in table:
        print(
            f"{r['class']} {r['metric']}: control {r['control']:.3f} -> timing {r['timing']:.3f}, "
            f"diff {r['diff']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}], "
            f"{r['seeds_better']}/3 seeds"
        )
    print(f"Wrote {TABLES / 'rr_timing.csv'} and {FIGURES / 'rr_timing.png'}")


def plot(table: list[dict]) -> None:
    rows = [r for r in table if r["metric"] == "ap"]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for i, r in enumerate(rows):
        ax.errorbar(
            i, r["diff"], yerr=[[r["diff"] - r["low"]], [r["high"] - r["diff"]]],
            fmt="o", color="tab:red" if r["primary"] else "tab:blue", capsize=4,
        )  # fmt: skip
    ax.axhline(0, color="grey", linestyle=":")
    ax.set_xticks(range(len(rows)), [r["class"] for r in rows])
    ax.set_ylabel("DS2 AP: timing minus control")
    ax.set_title("Beat timing as classifier input (95 % patient bootstrap)", fontsize=10)
    fig.tight_layout()
    save_figure_atomic(fig, FIGURES / "rr_timing.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
