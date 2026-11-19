import numpy as np
from sklearn.metrics import recall_score, precision_score

def get_metrics_at_k(y_true, y_prob, k_percent=20):
    cutoff = np.percentile(y_prob, 100 - k_percent)
    y_pred = (y_prob >= cutoff).astype(int)

    recall_at_k = recall_score(y_true, y_pred, zero_division=0)
    precision_at_k = precision_score(y_true, y_pred, zero_division=0)
    lift_at_k = precision_at_k / np.mean(y_true)

    return {
        "target_count": int(y_pred.sum()),
        "tp_count": int(((y_true == 1) & (y_pred == 1)).sum()),
        "recall_at_k": recall_at_k,
        "precision_at_k": precision_at_k,
        "lift_at_k": lift_at_k,
    }