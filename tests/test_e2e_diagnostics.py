from __future__ import annotations

import numpy as np

from ecgcrl.diagnostics import (
    compute_batch_support_distances,
    compute_score_bins,
    normalize_scores_for_ece,
)


def test_ece_identity_probability_bins():
    rows, summary = compute_score_bins(
        np.asarray([0.1, 0.2, 0.8, 0.9], dtype=np.float32),
        np.asarray([0.0, 0.0, 1.0, 1.0], dtype=np.float32),
        num_bins=2,
    )
    assert len(rows) == 2
    assert summary["num_examples"] == 4
    assert summary["score_calibration"] == "identity_probability"
    assert 0.0 <= float(summary["ece"]) <= 1.0
    assert rows[0]["count"] == 2
    assert rows[1]["count"] == 2


def test_score_normalization_uses_sigmoid_for_logit_like_scores():
    probs, mode = normalize_scores_for_ece(np.asarray([-2.0, 0.0, 2.0], dtype=np.float32))
    assert mode == "sigmoid_from_logit_like_score"
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)
    assert probs[0] < probs[1] < probs[2]


def test_batch_l2_support_distance_matches_paired_action_delta():
    obs = np.zeros((2, 3), dtype=np.float32)
    goals = np.zeros((2, 2), dtype=np.float32)
    replay_actions = np.asarray([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    actor_actions = np.asarray([[1.0, 0.0], [1.0, 2.0]], dtype=np.float32)
    distances = compute_batch_support_distances(
        obs,
        goals,
        replay_actions,
        actor_actions,
        mode="batch_l2",
    )
    np.testing.assert_allclose(distances, np.asarray([1.0, 4.0], dtype=np.float32))


def test_batch_knn_support_distance_uses_nearest_state_goal_actions():
    obs = np.asarray([[0.0], [0.1], [10.0]], dtype=np.float32)
    goals = np.zeros((3, 1), dtype=np.float32)
    replay_actions = np.asarray([[0.0], [0.2], [5.0]], dtype=np.float32)
    actor_actions = np.asarray([[0.21], [0.1], [4.9]], dtype=np.float32)
    distances = compute_batch_support_distances(
        obs,
        goals,
        replay_actions,
        actor_actions,
        mode="batch_knn",
        knn_k=2,
    )
    assert distances.shape == (3,)
    assert float(distances[0]) < 0.01
    assert float(distances[2]) < 0.02
