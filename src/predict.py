"""
Predicción de los partidos del Mundial 2026.

Entrena el ensemble de producción con TODO el histórico disponible (modelos base
hasta una fecha de corte reciente; pesos y calibración con el tramo más reciente),
deja el FeatureBuilder en su estado actual (al 2026-06-09) y predice cada fixture.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.load import load_results, load_fixtures_wc2026  # noqa: E402
from src.features.build import build_training_features, FeatureBuilder  # noqa: E402
from src.models.ensemble import Ensemble  # noqa: E402
from src.models.models import FEATURES, PoissonScoreModel  # noqa: E402

# Corte para separar entrenamiento de modelos base (resto -> validación/calibración).
BASE_TRAIN_END = pd.Timestamp("2023-07-01")


def train_production_ensemble(market_value_beta: float = 0.0,
                              verbose_mv: bool = False) -> tuple[Ensemble, FeatureBuilder, pd.DataFrame]:
    """
    Entrena el ensemble con todo el histórico. Si market_value_beta > 0, ajusta el Elo
    vigente de las selecciones hacia su fuerza implícita por valor de mercado (prior no
    validado en backtest; ver src/features/market_value.py). Por defecto desactivado.
    """
    res = load_results()
    X, fb = build_training_features(res)
    train = X[X["date"] < BASE_TRAIN_END]
    val = X[X["date"] >= BASE_TRAIN_END]
    ens = Ensemble().fit_base(train, train["result"].values)
    ens.fit_weights(val, val["result"].values)
    if market_value_beta > 0:
        from src.features.market_value import apply_to_elo
        apply_to_elo(fb.elo, beta=market_value_beta, verbose=verbose_mv)
    return ens, fb, X


def features_for_fixtures(fb: FeatureBuilder, fixtures: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in fixtures.itertuples(index=False):
        feat = fb.features(r.home_team, r.away_team, r.date, r.neutral, r.city)
        feat.update({
            "date": r.date, "home_team": r.home_team, "away_team": r.away_team,
            "city": r.city, "neutral": r.neutral,
            # columnas que el GLM Poisson espera al predecir (no se usan como target):
            "home_score": 0, "away_score": 0,
        })
        rows.append(feat)
    return pd.DataFrame(rows)


def predict_fixtures(ens: Ensemble, Xfx: pd.DataFrame) -> pd.DataFrame:
    proba = ens.predict_proba(Xfx)
    poisson: PoissonScoreModel = ens.models["poisson"]
    scorelines = poisson.predict_scoreline(Xfx)
    out = Xfx[["date", "home_team", "away_team", "city"]].copy()
    out["p_home"] = proba[:, 0]
    out["p_draw"] = proba[:, 1]
    out["p_away"] = proba[:, 2]
    out["lambda_home"] = [s["lambda_home"] for s in scorelines]
    out["lambda_away"] = [s["lambda_away"] for s in scorelines]
    out["marcador_prob"] = [f'{s["most_likely_score"][0]}-{s["most_likely_score"][1]}' for s in scorelines]
    out["p_over_2.5"] = [s["p_over_2_5"] for s in scorelines]
    return out


def main():
    print("Entrenando ensemble de producción (todo el histórico)...")
    ens, fb, _ = train_production_ensemble()
    print(f"Pesos: {ens.weights_report()}")

    fixtures = load_fixtures_wc2026()
    Xfx = features_for_fixtures(fb, fixtures)
    pred = predict_fixtures(ens, Xfx)

    pd.set_option("display.width", 200)
    print("\n=== Predicciones fase de grupos — Mundial 2026 (primeros 18 partidos) ===\n")
    show = pred.head(18).copy()
    for _, r in show.iterrows():
        fav = max([("local " + r.home_team, r.p_home), ("empate", r.p_draw), ("visita " + r.away_team, r.p_away)], key=lambda x: x[1])
        print(f"{r.date.date()}  {r.home_team:>22} vs {r.away_team:<22}  "
              f"L {r.p_home:.0%} / E {r.p_draw:.0%} / V {r.p_away:.0%}  "
              f"~{r.marcador_prob}  | fav: {fav[0]} ({fav[1]:.0%})")

    out_path = Path(__file__).resolve().parents[1] / "predictions" / "group_stage_predictions.csv"
    pred.to_csv(out_path, index=False)
    print(f"\nGuardado: {out_path}")


if __name__ == "__main__":
    main()
