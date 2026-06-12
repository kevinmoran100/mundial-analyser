"""
Backtest temporal del ensemble y los modelos base.

División temporal (sin leakage):
  train : partidos antes de TRAIN_END
  val   : entre TRAIN_END y VAL_END  (ajusta pesos del ensemble + calibración)
  test  : desde VAL_END en adelante  (evaluación honesta out-of-sample)

Reporta log-loss, Brier, RPS y accuracy de cada modelo y del ensemble, comparado
contra el baseline de frecuencias base. También evalúa el subconjunto de partidos
de torneos mayores (más representativo de un Mundial).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.load import load_results  # noqa: E402
from src.features.build import build_training_features  # noqa: E402
from src.models.ensemble import Ensemble  # noqa: E402
from src.evaluation import metrics  # noqa: E402

TRAIN_END = pd.Timestamp("2019-01-01")
VAL_END = pd.Timestamp("2022-06-01")

MAJOR_TOURNAMENTS = {
    "FIFA World Cup", "Copa América", "UEFA Euro", "African Cup of Nations",
    "AFC Asian Cup", "Gold Cup", "UEFA Nations League",
}


def _print_table(title, rows):
    print(f"\n=== {title} ===")
    hdr = f"{'modelo':<12}{'n':>7}{'log_loss':>10}{'brier':>9}{'rps':>9}{'accuracy':>10}"
    print(hdr)
    print("-" * len(hdr))
    for name, s in rows:
        print(f"{name:<12}{s['n']:>7}{s['log_loss']:>10}{s['brier']:>9}{s['rps']:>9}{s['accuracy']:>10}")


def run():
    print("Cargando datos y construyendo features...")
    res = load_results()
    X, _ = build_training_features(res)

    train = X[X["date"] < TRAIN_END]
    val = X[(X["date"] >= TRAIN_END) & (X["date"] < VAL_END)]
    test = X[X["date"] >= VAL_END].copy()
    print(f"train={len(train):,}  val={len(val):,}  test={len(test):,}")

    ens = Ensemble().fit_base(train, train["result"].values)
    ens.fit_weights(val, val["result"].values)
    print(f"\nPesos del ensemble: {ens.weights_report()}")

    # --- evaluación en TODO el test ---
    base = ens.predict_proba_base(test)
    ens_p = ens.predict_proba(test)
    y = test["result"].values
    rows = [(n, metrics.summary(y, p)) for n, p in base.items()]
    rows.append(("ENSEMBLE", metrics.summary(y, ens_p)))
    rows.append(("baseline", metrics.summary(y, metrics.baseline_proba(train["result"].values, len(test)))))
    _print_table(f"Test completo (desde {VAL_END.date()})", rows)

    # --- evaluación en torneos mayores ---
    mask = test["tournament"].isin(MAJOR_TOURNAMENTS).values
    if mask.sum() > 30:
        ym = y[mask]
        rows_m = [(n, metrics.summary(ym, p[mask])) for n, p in base.items()]
        rows_m.append(("ENSEMBLE", metrics.summary(ym, ens_p[mask])))
        rows_m.append(("baseline", metrics.summary(ym, metrics.baseline_proba(train["result"].values, int(mask.sum())))))
        _print_table("Test — solo torneos mayores", rows_m)

    # --- calibración del ensemble ---
    print("\n=== Calibración del ENSEMBLE (test completo) ===")
    print(f"{'bin':<12}{'n':>7}{'confianza':>11}{'acierto':>10}")
    for r in metrics.calibration_table(y, ens_p):
        print(f"{r['bin']:<12}{r['n']:>7}{r['confianza_media']:>11}{r['acierto_real']:>10}")


if __name__ == "__main__":
    run()
