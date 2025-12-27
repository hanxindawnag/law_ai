from __future__ import annotations
import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def micro_f1(y_true: np.ndarray, y_prob: np.ndarray, thresh: float = 0.5) -> float:
    y_pred = (y_prob >= thresh).astype(np.int32)
    tp = (y_true * y_pred).sum()
    fp = ((1 - y_true) * y_pred).sum()
    fn = (y_true * (1 - y_pred)).sum()
    denom = (2 * tp + fp + fn)
    return float((2 * tp) / denom) if denom > 0 else 0.0

def topk_hit(y_true: np.ndarray, y_prob: np.ndarray, k: int = 5) -> float:
                                             
    hits = 0
    for i in range(y_true.shape[0]):
        true_idx = np.where(y_true[i] > 0)[0]
        if true_idx.size == 0:
            continue
        topk = np.argsort(-y_prob[i])[:k]
        if np.intersect1d(true_idx, topk).size > 0:
            hits += 1
    return hits / max(1, y_true.shape[0])

def acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean()) if y_true.size else 0.0
