"""Métriques communes : PR-AUC, ROC-AUC, F1, rappel à précision fixée, ECE, calibration par température."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def recall_at_precision(y, p, target: float = 0.90) -> float:
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= target
    return float(rec[ok].max()) if ok.any() else 0.0


def best_f1_threshold(y, p) -> tuple[float, float]:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i]), float(f1[i])


def f1_at(y, p, t: float) -> float:
    pred = p >= t
    tp = float((pred & (y == 1)).sum())
    fp, fn = float((pred & (y == 0)).sum()), float((~pred & (y == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1.0)


def ece(y, p, n_bins: int = 15) -> float:
    """Erreur de calibration attendue d'un label binaire, classes à largeur égale."""
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def evaluate(Y: np.ndarray, P: np.ndarray, thresholds: list[float] | None = None) -> dict:
    """Métriques par label et moyennes. Seuil 0,5 global, et seuils par label s'ils sont fournis."""
    per = {}
    for j, l in enumerate(LABELS):
        y, p = Y[:, j], P[:, j]
        per[l] = {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
                  "f1_at_0.5": f1_at(y, p, 0.5), "recall_at_precision_0.90": recall_at_precision(y, p),
                  "ece": ece(y, p)}
        if thresholds is not None:
            per[l]["f1_at_threshold"] = f1_at(y, p, thresholds[j])
    keys = list(next(iter(per.values())).keys())
    macro = {k: float(np.mean([per[l][k] for l in LABELS])) for k in keys}
    return {"per_label": per, "macro": macro}


def fit_temperature(logits: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Une température par label, minimisant l'entropie croisée sur la validation."""
    z = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(Y, dtype=torch.float64)
    log_t = torch.zeros(z.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return log_t.exp().detach().numpy()


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))
