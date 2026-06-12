"""Métricas de evaluación probabilística para predicciones W/D/L (clases H,D,A)."""
from __future__ import annotations

import numpy as np

CLASSES = ["H", "D", "A"]
_IDX = {c: i for i, c in enumerate(CLASSES)}


def _onehot(y) -> np.ndarray:
    M = np.zeros((len(y), 3))
    for k, v in enumerate(y):
        M[k, _IDX[v]] = 1.0
    return M


def log_loss(y, proba: np.ndarray, eps: float = 1e-15) -> float:
    Y = _onehot(y)
    p = np.clip(proba, eps, 1 - eps)
    return float(-(Y * np.log(p)).sum(axis=1).mean())


def brier_score(y, proba: np.ndarray) -> float:
    """Brier multiclase (Rank Probability-agnóstico): media de la dist. euclídea^2."""
    Y = _onehot(y)
    return float(((proba - Y) ** 2).sum(axis=1).mean())


def rps(y, proba: np.ndarray) -> float:
    """
    Ranked Probability Score con orden ordinal H<D<A (penaliza más los errores 'lejanos',
    p.ej. predecir victoria local cuando ganó el visitante). Métrica estándar en fútbol.
    """
    Y = _onehot(y)
    cum_p = np.cumsum(proba, axis=1)
    cum_y = np.cumsum(Y, axis=1)
    r = proba.shape[1]  # nº de categorías; normalización estándar 1/(r-1)
    return float((((cum_p - cum_y) ** 2)[:, :-1].sum(axis=1) / (r - 1)).mean())


def accuracy(y, proba: np.ndarray) -> float:
    pred = np.array(CLASSES)[proba.argmax(axis=1)]
    return float((pred == np.asarray(y)).mean())


def summary(y, proba: np.ndarray) -> dict:
    return {
        "n": len(y),
        "log_loss": round(log_loss(y, proba), 4),
        "brier": round(brier_score(y, proba), 4),
        "rps": round(rps(y, proba), 4),
        "accuracy": round(accuracy(y, proba), 4),
    }


def calibration_table(y, proba: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Calibración de la probabilidad de la clase predicha (confianza vs acierto real)."""
    pred_idx = proba.argmax(axis=1)
    conf = proba.max(axis=1)
    correct = (np.array(CLASSES)[pred_idx] == np.asarray(y)).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for b in range(n_bins):
        m = (conf >= bins[b]) & (conf < bins[b + 1] if b < n_bins - 1 else conf <= bins[b + 1])
        if m.sum() == 0:
            continue
        rows.append({
            "bin": f"{bins[b]:.1f}-{bins[b+1]:.1f}",
            "n": int(m.sum()),
            "confianza_media": round(float(conf[m].mean()), 3),
            "acierto_real": round(float(correct[m].mean()), 3),
        })
    return rows


def baseline_proba(y_train, n: int) -> np.ndarray:
    """Baseline: frecuencias base de clase (para comparar el 'skill' del modelo)."""
    counts = np.array([np.mean(np.asarray(y_train) == c) for c in CLASSES])
    return np.tile(counts, (n, 1))
