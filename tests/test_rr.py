"""Beat-timing features and the classifier that takes them (Phase 18)."""

import numpy as np
import pytest
import torch

from simheart.classification.model import KachueeResNet, extra_features_of
from simheart.classification.train import ClassifierConfig, predict_scores, train_classifier
from simheart.data.rr import rr_from_annotations


def test_rr_features_measure_early_beats_against_the_local_rhythm():
    # Beats every 1 s at 360 Hz, with beat 6 arriving 0.4 s early (then the rhythm resumes).
    samples = np.arange(12) * 360.0
    samples[6] -= 144
    rr = rr_from_annotations(samples)
    assert rr.shape == (12, 2)
    assert rr[1, 0] == pytest.approx(1.0) and rr[1, 1] == pytest.approx(1.0)
    assert rr[6, 0] == pytest.approx(0.6)
    assert rr[6, 1] < 0.7  # early against the local rhythm
    assert rr[7, 0] == pytest.approx(1.4) and rr[7, 1] > 1.2
    assert rr[0, 0] == pytest.approx(np.median(rr[1:, 0])) and rr[0, 1] == 1.0  # first beat
    assert np.isfinite(rr).all() and (rr > 0).all()


def test_classifier_with_extra_features_keeps_the_plain_model_unchanged():
    plain, timed = KachueeResNet(), KachueeResNet(extra_features=2)
    assert plain(torch.randn(4, 216)).shape == (4,)
    assert plain(torch.randn(4, 1, 216)).shape == (4,)
    assert timed(torch.randn(4, 218)).shape == (4,)
    assert extra_features_of(plain.state_dict()) == 0
    assert extra_features_of(timed.state_dict()) == 2
    assert plain.state_dict().keys() == timed.state_dict().keys()


def test_training_and_scoring_with_timing_features():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(size=(64, 216)), rng.uniform(0.5, 1.5, (64, 2))], axis=1)
    y = (x[:, -1] < 1.0).astype(np.int64)  # the label depends only on a timing feature
    config = ClassifierConfig(lr=1e-2, batch_size=32, extra_features=2)
    state, losses = train_classifier(x, y, 3, config, torch.device("cpu"))
    scores = predict_scores(state, x, torch.device("cpu"))
    assert scores.shape == (64,) and np.isfinite(losses).all()
