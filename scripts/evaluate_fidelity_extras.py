"""The proposal's remaining fidelity measures: discriminative score, embeddings, wave intervals.

Run from the repository root, after scripts/evaluate_generators.py:

    .venv/bin/python scripts/evaluate_fidelity_extras.py

For S, V and F, it compares the saved synthetic beats (simulator, DCGAN and SimDCGAN, seeds
0-2) with the class's real training beats, the beats the generators learned from:

* **Wave intervals:** NeuroKit2's wave detection ("peak" method) on 500 beats per source
  and on 500 real beats: the share of beats where the Q, S and T offset are found, and the
  median Q-S and Q-to-T-offset intervals. On single real beats it is reliable for N and S but
  not for V and F (decision log §29), so only same-class comparisons are meaningful.
* **Discriminative score:** the real training beats are split at random into halves A and
  B, and a classifier (the project's ResNet) learns real vs synthetic on A plus as many
  synthetic beats. Scored on B plus as many other synthetic beats: |accuracy - 0.5|
  (0 = can't tell them apart, 0.5 = always right), and the AUC. A real-vs-real row (two
  disjoint quarters of the real beats in place of the synthetic ones) checks the score is
  near 0 when there is nothing to find.
* **Embeddings:** PCA and t-SNE of real, simulator, DCGAN and SimDCGAN beats (seed 0).

Memory: the wave detection runs first, in a pool of worker processes that load only
NumPy and NeuroKit2 (about 0.35 GB each; a worker that also loaded PyTorch took 0.8 GB and
twelve of them froze an 8 GB machine). The pool size comes from the memory free at the
start, keeping 2 GB for everything else, and the pool is stopped if free memory drops
below 1 GB. The GPU work runs afterwards, in this process only. Heavy libraries are
imported inside functions, because every worker re-imports this file.

Each finished source is saved at once to ``*.partial.jsonl``; after an interruption, run the
same command again and finished sources are skipped. The final tables replace the partial
files at the end.

Reads:  data/processed/{beats.npz, splits.json}, data/synthetic/<method>/<class>_s<seed>.npz
Writes: outputs/tables/{discriminative_score.csv, wave_intervals.csv},
        outputs/figures/embedding_{S,V,F}.png
"""

import argparse
import csv
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

from simheart.memory import meminfo, safe_workers

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
SYNTHETIC = ROOT / "data" / "synthetic"
TABLES, FIGURES = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures"
WAVES_TABLE, SCORES_TABLE = TABLES / "wave_intervals.csv", TABLES / "discriminative_score.csv"
METHODS = ["simulator", "dcgan", "simdcgan"]
COLORS = {"real": "k", "simulator": "tab:green", "dcgan": "tab:orange", "simdcgan": "tab:red"}
N_WAVES = 500  # beats per source for the wave intervals
N_EMBED = 772  # beats per source in the embedding plots (at most the class size)
CHUNK = 50  # beats per worker task
PER_WORKER_GB = 0.45  # one wave worker peaked at 0.21 GB (trial on F); about twice that
RESERVE_GB = 2.0  # left free for the system, the editor and this process
MIN_FREE_GB = 1.0  # stop the pool below this
CHECK_EVERY = 2.0  # seconds between memory checks


# ---------------------------------------------------------------------------- inputs


def real_unit(beat_type: str) -> np.ndarray:
    from simheart.data.dataset import load_split
    from simheart.data.scaling import minmax_to_sim_range, sim_to_unit

    beats = load_split(PROCESSED, "train", classes=[beat_type])["X"]
    return sim_to_unit(minmax_to_sim_range(beats)).astype(np.float32)


def synthetic_unit(method: str, beat_type: str, seed: int) -> np.ndarray:
    from simheart.data.scaling import sim_to_unit
    from simheart.data.synthetic import load_synthetic

    beats, _, _ = load_synthetic(SYNTHETIC, method, beat_type, seed)
    return sim_to_unit(beats).astype(np.float32)  # saved already min-max scaled


def real_order(n: int) -> np.ndarray:
    """One fixed shuffle of a class's real beats, shared by every measure."""
    return np.random.default_rng(0).permutation(n)


# ------------------------------------------------------------------- partial results


def partial_path(table: Path) -> Path:
    return table.with_suffix(".partial.jsonl")


def read_partial(table: Path) -> dict[str, dict]:
    """Rows already finished, by key: the final table, then the partial file on top.

    A cut-off last line from a crash is ignored, so that source is simply redone.
    """
    rows = {}
    if table.exists():
        with open(table, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows[key_of(row["class"], row["method"], row["seed"])] = {
                    "key": key_of(row["class"], row["method"], row["seed"]),
                    **row,
                }
    path = partial_path(table)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[row["key"]] = row
    return rows


def append_partial(table: Path, row: dict) -> None:
    path = partial_path(table)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()


def key_of(beat_type: str, method: str, seed) -> str:
    return f"{beat_type}/{method}/{seed}"


# --------------------------------------------------------------- phase 1: wave intervals


def wave_jobs(classes: list[str], seeds: list[int], done: dict) -> dict[str, np.ndarray]:
    jobs = {}
    for beat_type in classes:
        if key_of(beat_type, "real", "") not in done:
            real = real_unit(beat_type)
            jobs[key_of(beat_type, "real", "")] = real[real_order(len(real))[:N_WAVES]]
        for seed in seeds:
            for method in METHODS:
                if key_of(beat_type, method, seed) not in done:
                    jobs[key_of(beat_type, method, seed)] = synthetic_unit(method, beat_type, seed)[
                        :N_WAVES
                    ]
    return jobs


def wave_row(key: str, found: np.ndarray) -> dict:
    beat_type, method, seed = key.split("/")
    q_to_s, q_to_t = found.T

    def median(values: np.ndarray):
        return float(np.nanmedian(values)) if np.isfinite(values).any() else ""

    return {
        "key": key,
        "class": beat_type,
        "method": method,
        "seed": seed,
        "n": len(found),
        "qs_found": float(np.isfinite(q_to_s).mean()),
        "qs_median_ms": median(q_to_s),
        "qt_found": float(np.isfinite(q_to_t).mean()),
        "qt_median_ms": median(q_to_t),
    }


def run_waves(classes: list[str], seeds: list[int], per_worker_gb: float) -> None:
    from simheart.evaluation.waves import wave_intervals

    done = read_partial(WAVES_TABLE)
    jobs = wave_jobs(classes, seeds, done)
    if not jobs:
        print("Wave intervals: all sources already done", flush=True)
        return
    start = meminfo()["available"]
    workers = safe_workers(per_worker_gb, RESERVE_GB, start)
    print(
        f"Wave intervals: {len(jobs)} sources, {workers} workers "
        f"({start:.1f} GB free at the start)",
        flush=True,
    )
    lowest = start
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        pending = {
            key: [
                pool.apply_async(wave_intervals, (beats[i : i + CHUNK],))
                for i in range(0, len(beats), CHUNK)
            ]
            for key, beats in jobs.items()
        }
        while pending:
            for key in [k for k, parts in pending.items() if all(p.ready() for p in parts)]:
                row = wave_row(key, np.concatenate([p.get() for p in pending.pop(key)]))
                append_partial(WAVES_TABLE, row)
                print(f"  {key}: Q-S found {row['qs_found']:.2f}", flush=True)
            free = meminfo()["available"]
            lowest = min(lowest, free)
            if free < MIN_FREE_GB:
                pool.terminate()
                raise SystemExit(
                    f"Stopped: only {free:.2f} GB free. Finished sources are saved; close "
                    "other programs, or pass a larger --per-worker-gb, and run again."
                )
            if pending:
                time.sleep(CHECK_EVERY)
    print(
        f"Wave intervals done; lowest free memory {lowest:.1f} GB, "
        f"about {(start - lowest) / workers:.2f} GB per worker",
        flush=True,
    )


# ------------------------------------------- phase 2: discriminative score, embeddings


def run_scores(classes: list[str], seeds: list[int]) -> None:
    from simheart.evaluation.fidelity import discriminative_score
    from simheart.utils import get_device, set_seed

    done = read_partial(SCORES_TABLE)
    device = get_device()
    for beat_type in classes:
        real = real_unit(beat_type)
        order = real_order(len(real))
        half = len(real) // 2
        real_a, real_b = real[order[:half]], real[order[half : 2 * half]]
        key = key_of(beat_type, "real", "")
        if key not in done:
            # Reference: real against real, with disjoint quarters standing in for the
            # synthetic beats. A correct score is near 0 here.
            q = half // 2
            set_seed(0)
            result = discriminative_score(
                real_a[:q], real_a[q : 2 * q], real_b[:q], real_b[q : 2 * q], device, 0
            )
            row = {"key": key, "class": beat_type, "method": "real", "seed": "", **result}
            append_partial(SCORES_TABLE, row)
            print(f"  {key}: score {result['score']:.3f}, AUC {result['auc']:.3f}", flush=True)
        for seed in seeds:
            for method in METHODS:
                key = key_of(beat_type, method, seed)
                if key in done:
                    continue
                synthetic = synthetic_unit(method, beat_type, seed)
                set_seed(seed)
                result = discriminative_score(
                    real_a, synthetic[:half], real_b, synthetic[half : 2 * half], device, seed
                )
                row = {"key": key, "class": beat_type, "method": method, "seed": seed, **result}
                append_partial(SCORES_TABLE, row)
                print(f"  {key}: score {result['score']:.3f}, AUC {result['auc']:.3f}", flush=True)


def embedding_figure(beat_type: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    from simheart.reporting import save_figure_atomic

    real = real_unit(beat_type)
    sources = {"real": real[real_order(len(real))[:N_EMBED]]}
    for method in METHODS:
        sources[method] = synthetic_unit(method, beat_type, 0)[: len(sources["real"])]
    names = list(sources)
    x = np.concatenate([sources[s] for s in names])
    owner = np.concatenate([[s] * len(sources[s]) for s in names])
    pca = PCA(n_components=2, random_state=0).fit_transform(x)
    tsne = TSNE(n_components=2, init="pca", perplexity=30, random_state=0).fit_transform(x)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, points, title in [(axes[0], pca, "PCA"), (axes[1], tsne, "t-SNE")]:
        for s in names:
            pick = owner == s
            label = "real (training)" if s == "real" else f"{s} (seed 0)"
            ax.scatter(*points[pick].T, s=4, alpha=0.45, color=COLORS[s], label=label)
        ax.set_title(f"{beat_type}: {title}")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].legend(markerscale=3, fontsize=8, loc="best")
    fig.suptitle(f"Real and synthetic {beat_type} beats, {len(sources['real'])} per source")
    fig.tight_layout()
    save_figure_atomic(fig, FIGURES / f"embedding_{beat_type}.png")
    plt.close(fig)
    print(f"  embedding_{beat_type}.png", flush=True)


# ------------------------------------------------------------------------------ main


def write_tables(classes: list[str], seeds: list[int]) -> None:
    """Final CSVs from the partial files, once every expected source is in them."""
    from simheart.reporting import write_csv_atomic

    expected = {key_of(c, m, s) for c in classes for s in seeds for m in METHODS}
    for table, extra in [(WAVES_TABLE, {key_of(c, "real", "") for c in classes}),
                         (SCORES_TABLE, {key_of(c, "real", "") for c in classes})]:  # fmt: skip
        rows = read_partial(table)
        missing = (expected | extra) - set(rows)
        if missing:
            raise SystemExit(f"{table.name}: missing {sorted(missing)}; run again")
        ordered = sorted(rows.values(), key=lambda r: (r["class"], r["method"], str(r["seed"])))
        write_csv_atomic(table, [{k: v for k, v in r.items() if k != "key"} for r in ordered])
        partial_path(table).unlink(missing_ok=True)
        print(f"Wrote {table.relative_to(ROOT)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--classes", nargs="+", default=["S", "V", "F"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--per-worker-gb", type=float, default=PER_WORKER_GB)
    parser.add_argument(
        "--waves-only", action="store_true", help="stop after the wave intervals (a trial run)"
    )
    args = parser.parse_args()
    run_waves(args.classes, args.seeds, args.per_worker_gb)
    if args.waves_only:
        return
    print("Discriminative scores:", flush=True)
    run_scores(args.classes, args.seeds)
    print("Embeddings:", flush=True)
    for beat_type in args.classes:
        embedding_figure(beat_type)
    if set(args.classes) == {"S", "V", "F"} and args.seeds == [0, 1, 2]:
        write_tables(args.classes, args.seeds)
    else:
        print("Partial run: tables are written only for the full set of classes and seeds")


if __name__ == "__main__":
    main()
