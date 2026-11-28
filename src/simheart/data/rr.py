"""Beat timing (RR-interval) features for the supplementary timing study (Phase 18).

Two features per beat, from the raw MIT-BIH annotations (decision log §31):

* ``pre_rr``: time since the previous annotated beat, in seconds;
* ``local_ratio``: ``pre_rr`` divided by the mean of the last ``window`` RR intervals that
  end at this beat (1 = on rhythm, below 1 = early, as S beats tend to be).

Every beat annotation counts as a beat, including beats left out of the dataset (paced or
unclassifiable), so the timing is the true rhythm. Both features look backward only. The
first beat of a record has no previous beat; it gets the record's median ``pre_rr`` and a
ratio of 1.
"""

import json
from pathlib import Path

import numpy as np

from simheart.data.dataset import BEATS_FILE, SPLITS_FILE
from simheart.data.labels import is_beat_symbol
from simheart.data.mitbih import SAMPLING_RATE

RR_FILE = "rr_features.npz"
FEATURES = ("pre_rr", "local_ratio")
WINDOW = 10
# Both features are capped at 3 (seconds, and times the local rhythm) when loaded: a few
# beats follow long gaps without annotations (up to 100 s), which would dominate the input.
# Affects 40 and 36 of the 100,685 beats (decision log §31).
CAP = 3.0


def rr_from_annotations(beat_samples: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Features for every beat of one record, given all beat positions in samples: [n, 2]."""
    beat_samples = np.asarray(beat_samples, dtype=np.float64)
    pre = np.full(len(beat_samples), np.nan)
    pre[1:] = np.diff(beat_samples) / SAMPLING_RATE
    known = pre[1:]
    fill = float(np.median(known)) if len(known) else 1.0
    pre[0] = fill
    ratio = np.ones(len(beat_samples))
    for i in range(1, len(beat_samples)):
        recent = pre[max(1, i - window + 1) : i + 1]
        ratio[i] = pre[i] / recent.mean()
    return np.stack([pre, ratio], axis=1)


def rr_features(raw_dir: str | Path, records: np.ndarray, r_peaks: np.ndarray) -> np.ndarray:
    """Features for the dataset's beats ([N, 2], same order as ``records``/``r_peaks``)."""
    import wfdb  # only needed when the cache is built

    out = np.full((len(records), len(FEATURES)), np.nan)
    for name in np.unique(records):
        annotation = wfdb.rdann(str(Path(raw_dir) / str(name)), "atr")
        beats = np.array(
            [s for s, sym in zip(annotation.sample, annotation.symbol, strict=True)
             if is_beat_symbol(sym)]
        )  # fmt: skip
        features = rr_from_annotations(beats)
        rows = np.flatnonzero(records == name)
        index = np.searchsorted(beats, r_peaks[rows])
        if not np.array_equal(beats[np.minimum(index, len(beats) - 1)], r_peaks[rows]):
            raise ValueError(f"record {name}: an R peak is not a beat annotation")
        out[rows] = features[index]
    return out


def build_cache(processed_dir: str | Path, raw_dir: str | Path) -> Path:
    """Compute the features for every prepared beat and save them next to beats.npz."""
    processed_dir = Path(processed_dir)
    with np.load(processed_dir / BEATS_FILE) as data:
        features = rr_features(raw_dir, data["record"], data["r_peak"])
    path = processed_dir / RR_FILE
    np.savez(path, rr=features.astype(np.float32), features=np.array(FEATURES))
    return path


def load_rr(processed_dir: str | Path, split: str) -> np.ndarray:
    """The cached features of one split (capped at ``CAP``), in ``load_split``'s beat order."""
    processed_dir = Path(processed_dir)
    splits = json.loads((processed_dir / SPLITS_FILE).read_text(encoding="utf-8"))
    with np.load(processed_dir / BEATS_FILE) as data:
        mask = np.isin(data["record"], splits["records"][split])
    with np.load(processed_dir / RR_FILE) as cache:
        return np.minimum(cache["rr"][mask], CAP)
