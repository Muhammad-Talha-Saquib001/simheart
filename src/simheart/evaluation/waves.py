"""Q-S and Q-to-T-offset intervals of single beats, from NeuroKit2's wave detection.

Imports only NumPy and NeuroKit2, never PyTorch, so worker processes stay small (about
0.35 GB each instead of 0.8 GB): scripts/evaluate_fidelity_extras.py runs it in a pool.
"""

import warnings

import numpy as np

R_PEAK = 72  # sample index of the R peak in every window
REPEATS = 20  # copies per beat: NeuroKit2 can't segment a single 216-sample window


def _one_beat(beat: np.ndarray, sampling_rate: int) -> tuple[float, float]:
    import neurokit2 as nk  # slow to import; only needed here

    n = len(beat)
    signal = np.tile(beat, REPEATS)
    peaks = np.arange(REPEATS) * n + R_PEAK
    middle = REPEATS // 2
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, waves = nk.ecg_delineate(
                signal, {"ECG_R_Peaks": peaks}, sampling_rate=sampling_rate, method="peak"
            )
    except (ValueError, IndexError):
        return np.nan, np.nan

    def at(name: str) -> float:
        values = np.asarray(waves.get(name, []), dtype=float)
        return values[middle] - middle * n if len(values) > middle else np.nan

    q, s, t_end = at("ECG_Q_Peaks"), at("ECG_S_Peaks"), at("ECG_T_Offsets")
    ms = 1000 / sampling_rate
    q_to_s = (s - q) * ms if q < R_PEAK < s else np.nan
    q_to_t = (t_end - q) * ms if q < R_PEAK < t_end < n else np.nan
    return q_to_s, q_to_t


def wave_intervals(beats: np.ndarray, sampling_rate: int = 360) -> np.ndarray:
    """Per beat [N, 2]: Q-peak-to-S-peak and Q-peak-to-T-offset in ms, NaN when not found.

    Beats are [N, 216] with the R peak at sample 72, on any amplitude scale (the detection
    doesn't depend on it). Each beat is repeated ``REPEATS`` times so NeuroKit2's "peak"
    method has the context it needs; the middle copy is read. A T offset beyond the window
    counts as not found.
    """
    return np.array([_one_beat(np.asarray(b, dtype=float), sampling_rate) for b in beats]).reshape(
        -1, 2
    )
