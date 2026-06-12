"""
Ensemble de los modelos base. Combina P(H,D,A) de Poisson/Elo/XGBoost mediante una
combinación convexa de pesos optimizada por log-loss sobre un periodo de validación,
y aplica una calibración de temperatura para corregir sobre/infra-confianza.

Diseño anti-leakage: los pesos y la temperatura se ajustan SOLO con el periodo de
validación (posterior al entrenamiento de los modelos base), nunca con el test.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.models import PoissonScoreModel, EloModel, GradientBoostModel, CLASSES  # noqa: E402
from src.evaluation.metrics import log_loss  # noqa: E402


def _temperature_scale(proba: np.ndarray, T: float) -> np.ndarray:
    logits = np.log(np.clip(proba, 1e-12, 1))
    z = logits / T
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class Ensemble:
    def __init__(self):
        self.models = {
            "poisson": PoissonScoreModel(),
            "elo": EloModel(),
            "xgb": GradientBoostModel(),
        }
        self.weights = None
        self.temperature = 1.0
        self.names = list(self.models)

    def fit_base(self, X_train: pd.DataFrame, y_train) -> "Ensemble":
        for name, m in self.models.items():
            m.fit(X_train, y_train)
        return self

    def _stack(self, X: pd.DataFrame) -> np.ndarray:
        """Tensor (n_models, n, 3) con las predicciones de cada modelo base."""
        return np.stack([self.models[n].predict_proba(X) for n in self.names])

    def fit_weights(self, X_val: pd.DataFrame, y_val) -> "Ensemble":
        P = self._stack(X_val)  # (m, n, 3)
        m = P.shape[0]

        def neg_ll(params):
            w = np.exp(params) / np.exp(params).sum()  # softmax -> simplex
            mix = np.tensordot(w, P, axes=(0, 0))
            return log_loss(y_val, mix)

        res = minimize(neg_ll, np.zeros(m), method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 2000})
        self.weights = np.exp(res.x) / np.exp(res.x).sum()

        # calibración por temperatura sobre la mezcla
        mix = np.tensordot(self.weights, P, axes=(0, 0))

        def neg_ll_T(t):
            return log_loss(y_val, _temperature_scale(mix, np.exp(t[0])))

        rt = minimize(neg_ll_T, [0.0], method="Nelder-Mead",
                      options={"xatol": 1e-4, "fatol": 1e-6})
        self.temperature = float(np.exp(rt.x[0]))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        P = self._stack(X)
        w = self.weights if self.weights is not None else np.ones(P.shape[0]) / P.shape[0]
        mix = np.tensordot(w, P, axes=(0, 0))
        return _temperature_scale(mix, self.temperature)

    def predict_proba_base(self, X: pd.DataFrame) -> dict:
        return {n: self.models[n].predict_proba(X) for n in self.names}

    def weights_report(self) -> dict:
        if self.weights is None:
            return {}
        return {n: round(float(w), 3) for n, w in zip(self.names, self.weights)} | {
            "temperature": round(self.temperature, 3)
        }
