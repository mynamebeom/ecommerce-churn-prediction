import numpy as np


def get_metrics_at_k(y_true, y_prob, k_percent=20):
    """Select the top budgeted share, breaking score ties by input order."""
    labels = np.asarray(y_true)
    scores = np.asarray(y_prob, dtype=float)
    if labels.ndim != 1 or labels.shape != scores.shape or not labels.size:
        raise ValueError("Labels and scores must be non-empty 1D arrays of equal length")
    if not 0 < k_percent <= 100:
        raise ValueError("k_percent must be in (0, 100]")

    target_count = int(np.ceil(labels.size * k_percent / 100))
    selected = np.argsort(-scores, kind="stable")[:target_count]
    positives = np.count_nonzero(labels == 1)
    tp_count = int(np.count_nonzero(labels[selected] == 1))
    precision = tp_count / target_count
    return {
        "target_count": target_count,
        "tp_count": tp_count,
        "precision_at_k": precision,
        "recall_at_k": tp_count / positives if positives else 0.0,
        "lift_at_k": precision / (positives / labels.size) if positives else float("nan"),
    }
