"""
Modelos base del ensemble. Interfaz común:
    fit(X_df, y)              y in {'H','D','A'} (perspectiva del local)
    predict_proba(X_df) -> np.ndarray  columnas [P(H), P(D), P(A)]

Modelos:
  - PoissonScoreModel : dos GLM Poisson (goles local/visita) + corrección Dixon-Coles
                        de marcadores bajos -> matriz de marcadores -> W/D/L, over/under.
  - EloModel          : regresión logística multinomial sobre la diferencia de Elo.
  - GradientBoostModel: XGBoost multiclase sobre todas las features.

El orden de clases es SIEMPRE ['H','D','A'] (alfabético no; lo fijamos explícitamente).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression
import statsmodels.api as sm
import statsmodels.formula.api as smf
from xgboost import XGBClassifier

CLASSES = ["H", "D", "A"]

# Variables que consumen los modelos basados en features.
FEATURES = [
    "elo_diff", "elo_winprob_home",
    "form_diff", "form_home_ppg", "form_away_ppg",
    "gf_home", "ga_home", "gf_away", "ga_away",
    "attack_vs_defense_home", "attack_vs_defense_away",
    "neutral", "home_is_host", "away_is_host",
    "venue_altitude", "venue_heat",
    "rest_diff", "load_diff",
    "h2h_n", "h2h_home_ppg", "same_confed",
]

POISSON_FEATURES = [
    "elo_diff", "neutral", "home_is_host", "away_is_host",
    "gf_home", "ga_home", "gf_away", "ga_away", "venue_altitude",
]


class EloModel:
    """Logística multinomial sobre la diferencia de Elo (+ neutralidad)."""

    def __init__(self):
        self.clf = LogisticRegression(max_iter=1000)  # lbfgs -> multinomial por defecto
        self.cols = ["elo_diff", "elo_winprob_home", "neutral"]

    def fit(self, X: pd.DataFrame, y):
        self.clf.fit(X[self.cols].values, y)
        self._order = list(self.clf.classes_)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(X[self.cols].values)
        idx = [self._order.index(c) for c in CLASSES]
        return p[:, idx]


class GradientBoostModel:
    """XGBoost multiclase sobre el set completo de features."""

    def __init__(self, **kw):
        params = dict(
            n_estimators=400, max_depth=4, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.8, min_child_weight=5,
            reg_lambda=1.5, objective="multi:softprob", num_class=3,
            eval_metric="mlogloss", n_jobs=-1, random_state=42,
        )
        params.update(kw)
        self.clf = XGBClassifier(**params)
        self._map = {"H": 0, "D": 1, "A": 2}

    def fit(self, X: pd.DataFrame, y):
        y_enc = np.array([self._map[v] for v in y])
        self.clf.fit(X[FEATURES].values, y_enc)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        # XGBoost devuelve en orden 0,1,2 == H,D,A
        return self.clf.predict_proba(X[FEATURES].values)


class PoissonScoreModel:
    """
    Dos GLM Poisson para goles de local y visita, con corrección Dixon-Coles de
    marcadores bajos (parámetro rho). Produce la matriz de marcadores y de ahí las
    probabilidades W/D/L, además de utilidades over/under y marcador más probable.
    """

    def __init__(self, max_goals: int = 10, rho: float = -0.05):
        self.max_goals = max_goals
        self.rho = rho
        self.model_home = None
        self.model_away = None

    def _design(self, X: pd.DataFrame) -> np.ndarray:
        return sm.add_constant(X[POISSON_FEATURES].astype(float).values, has_constant="add")

    def fit(self, X: pd.DataFrame, y=None):
        Xd = self._design(X)
        self.model_home = sm.GLM(X["home_score"].astype(float).values, Xd,
                                 family=sm.families.Poisson()).fit()
        self.model_away = sm.GLM(X["away_score"].astype(float).values, Xd,
                                 family=sm.families.Poisson()).fit()
        return self

    def expected_goals(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        Xd = self._design(X)
        return np.asarray(self.model_home.predict(Xd)), np.asarray(self.model_away.predict(Xd))

    def _dc_tau(self, i, j, lam_h, lam_a):
        """Corrección Dixon-Coles para marcadores bajos (0-0,1-0,0-1,1-1)."""
        rho = self.rho
        if i == 0 and j == 0:
            return 1 - lam_h * lam_a * rho
        if i == 0 and j == 1:
            return 1 + lam_h * rho
        if i == 1 and j == 0:
            return 1 + lam_a * rho
        if i == 1 and j == 1:
            return 1 - rho
        return 1.0

    def score_matrix(self, lam_h: float, lam_a: float) -> np.ndarray:
        n = self.max_goals + 1
        ph = poisson.pmf(np.arange(n), lam_h)
        pa = poisson.pmf(np.arange(n), lam_a)
        M = np.outer(ph, pa)
        for i in range(min(2, n)):
            for j in range(min(2, n)):
                M[i, j] *= self._dc_tau(i, j, lam_h, lam_a)
        return M / M.sum()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        lam_h, lam_a = self.expected_goals(X)
        out = np.zeros((len(X), 3))
        for k in range(len(X)):
            M = self.score_matrix(float(lam_h[k]), float(lam_a[k]))
            out[k, 0] = np.tril(M, -1).sum()  # H: local marca más
            out[k, 1] = np.trace(M)           # D: empate
            out[k, 2] = np.triu(M, 1).sum()   # A: visita marca más
        return out

    def top_scorelines(self, X: pd.DataFrame, n: int = 3) -> list[list[dict]]:
        """Los n marcadores más probables por partido, con su probabilidad."""
        lam_h, lam_a = self.expected_goals(X)
        out = []
        for k in range(len(X)):
            M = self.score_matrix(float(lam_h[k]), float(lam_a[k]))
            flat = [((i, j), M[i, j]) for i in range(M.shape[0]) for j in range(M.shape[1])]
            flat.sort(key=lambda x: -x[1])
            out.append([{"score": f"{i}-{j}", "p": round(float(p), 3)} for (i, j), p in flat[:n]])
        return out

    def scoreline_by_outcome(self, X: pd.DataFrame) -> list[dict]:
        """Marcador más probable condicionado a cada resultado (H/D/A) por partido."""
        lam_h, lam_a = self.expected_goals(X)
        out = []
        for k in range(len(X)):
            M = self.score_matrix(float(lam_h[k]), float(lam_a[k]))
            n = M.shape[0]
            best = {"H": (None, -1.0), "D": (None, -1.0), "A": (None, -1.0)}
            for i in range(n):
                for j in range(n):
                    o = "H" if i > j else ("A" if j > i else "D")
                    if M[i, j] > best[o][1]:
                        best[o] = ((i, j), M[i, j])
            out.append({o: f"{best[o][0][0]}-{best[o][0][1]}" for o in "HDA"})
        return out

    def predict_scoreline(self, X: pd.DataFrame) -> list[dict]:
        """Para cada fila: marcador más probable, lambdas, P(over 2.5)."""
        lam_h, lam_a = self.expected_goals(X)
        res = []
        for k in range(len(X)):
            M = self.score_matrix(float(lam_h[k]), float(lam_a[k]))
            i, j = np.unravel_index(M.argmax(), M.shape)
            over25 = sum(M[a, b] for a in range(M.shape[0]) for b in range(M.shape[1]) if a + b >= 3)
            res.append({
                "lambda_home": float(lam_h[k]), "lambda_away": float(lam_a[k]),
                "most_likely_score": (int(i), int(j)),
                "p_over_2_5": float(over25),
            })
        return res
