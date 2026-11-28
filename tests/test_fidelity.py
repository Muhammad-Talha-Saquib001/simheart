import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from simheart.data.scaling import minmax_to_sim_range, sim_to_unit
from simheart.evaluation import discriminative_score, wave_intervals
from simheart.simulator import TYPICAL_PARAMS, EcgSyn

pytest.importorskip("neurokit2")

ROOT = Path(__file__).resolve().parents[1]


def simulated(n: int, seed: int = 0) -> np.ndarray:
    """N-like beats on the classifier's [-1, 1] scale, with small parameter changes."""
    generator = torch.Generator().manual_seed(seed)
    params = TYPICAL_PARAMS["N"].repeat(n, 1, 1)
    params = params * (1 + 0.05 * torch.randn(params.shape, generator=generator))
    with torch.no_grad():
        beats = EcgSyn()(params).numpy()
    return sim_to_unit(minmax_to_sim_range(beats)).astype(np.float32)


def test_discriminative_score_is_low_for_the_same_beats_and_high_for_noise():
    device = torch.device("cpu")
    beats = simulated(256)
    args = {"device": device, "steps": 60}
    same = discriminative_score(beats[:64], beats[64:128], beats[128:192], beats[192:], **args)
    noise = np.random.default_rng(0).uniform(-1, 1, (128, 216)).astype(np.float32)
    apart = discriminative_score(beats[:64], noise[:64], beats[128:192], noise[64:], **args)
    assert same["score"] < 0.15
    assert apart["score"] > 0.4 and apart["auc"] > 0.95


def test_wave_intervals_of_simulated_beats_are_plausible():
    intervals = wave_intervals(simulated(4))
    assert intervals.shape == (4, 2) and np.isfinite(intervals).all()
    q_to_s, q_to_t = intervals.T
    assert ((q_to_s > 20) & (q_to_s < 160)).all()
    assert ((q_to_t > q_to_s) & (q_to_t < 600)).all()


def test_wave_intervals_of_a_flat_beat_are_not_found():
    assert np.isnan(wave_intervals(np.zeros((1, 216)))).all()


def test_safe_workers_fits_free_memory_and_stays_in_bounds():
    from simheart.memory import safe_workers

    assert safe_workers(0.45, reserve_gb=2.0, available_gb=6.4, cap=11) == 9
    assert safe_workers(0.45, reserve_gb=2.0, available_gb=20.0, cap=11) == 11
    assert safe_workers(0.45, reserve_gb=2.0, available_gb=1.5, cap=11) == 1


def test_the_wave_module_does_not_load_pytorch():
    code = "import sys, simheart.evaluation.waves; print('torch' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip() == "False"


def test_finished_sources_are_kept_and_a_cut_off_line_is_ignored(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "extras", ROOT / "scripts" / "evaluate_fidelity_extras.py"
    )
    extras = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extras)
    table = tmp_path / "waves.csv"
    extras.append_partial(table, {"key": "V/dcgan/0", "qs_found": 0.5})
    extras.append_partial(table, {"key": "V/dcgan/1", "qs_found": 0.6})
    with open(extras.partial_path(table), "a") as f:
        f.write('{"key": "V/dcgan/2", "qs_')  # a crash mid-write
    assert set(extras.read_partial(table)) == {"V/dcgan/0", "V/dcgan/1"}
    monkeypatch.setattr(extras, "real_unit", lambda c: np.zeros((10, 216), np.float32))
    monkeypatch.setattr(extras, "synthetic_unit", lambda m, c, s: np.zeros((10, 216)))
    jobs = extras.wave_jobs(["V"], [0, 1], extras.read_partial(table))
    assert set(jobs) == {"V/real/", "V/simulator/0", "V/simdcgan/0", "V/simulator/1",
                         "V/simdcgan/1"}  # fmt: skip
