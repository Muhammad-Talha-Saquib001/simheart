"""Discriminative score: how well a classifier tells real beats from synthetic ones.

Takes beats on the classifier's [-1, 1] scale, [N, 216]. 0 = it can't tell them apart,
0.5 = it is always right. The wave intervals are in :mod:`simheart.evaluation.waves`.
"""

import math

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from simheart.classification.train import ClassifierConfig, predict_scores, train_classifier

DISCRIMINATOR_BATCH = 64
DISCRIMINATOR_STEPS = 600  # at least this many updates, so small classes are trained too


def discriminative_score(
    real_a: np.ndarray,
    synthetic_a: np.ndarray,
    real_b: np.ndarray,
    synthetic_b: np.ndarray,
    device: torch.device,
    seed: int = 0,
    steps: int = DISCRIMINATOR_STEPS,
) -> dict[str, float]:
    """Train real (1) vs synthetic (0) on set A, score the held-out set B.

    Returns ``score`` = |accuracy - 0.5| at threshold 0.5 on B with both groups weighted
    equally, and the ``auc`` on B. The classifier is the project's ResNet, trained for at
    least ``steps`` mini-batches of 64 whatever the class size.
    """
    x = np.concatenate([real_a, synthetic_a]).astype(np.float32)
    y = np.concatenate([np.ones(len(real_a)), np.zeros(len(synthetic_a))]).astype(np.float32)
    epochs = math.ceil(steps / math.ceil(len(x) / DISCRIMINATOR_BATCH))
    config = ClassifierConfig(batch_size=DISCRIMINATOR_BATCH)
    state, _ = train_classifier(x, y, epochs, config, device, seed=seed)
    p_real = predict_scores(state, real_b.astype(np.float32), device)
    p_synthetic = predict_scores(state, synthetic_b.astype(np.float32), device)
    accuracy = 0.5 * ((p_real >= 0.5).mean() + (p_synthetic < 0.5).mean())
    labels = np.concatenate([np.ones(len(p_real)), np.zeros(len(p_synthetic))])
    auc = roc_auc_score(labels, np.concatenate([p_real, p_synthetic]))
    return {"score": float(abs(accuracy - 0.5)), "auc": float(auc)}
