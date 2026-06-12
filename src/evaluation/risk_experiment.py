"""
Experimento: ¿qué pasa si introducimos "azar dirigido" en las predicciones en vez de
ir siempre al favorito?

Estrategia con perilla de riesgo r ∈ [0,1]:
  - para cada partido, con prob. r se MUESTREA el resultado de la distribución del modelo;
    con prob. (1-r) se elige el favorito (argmax).
  r=0 -> siempre favorito (máximo acierto esperado). r=1 -> siempre muestreo.

Mide sobre el set de test (torneos mayores recientes), promediando varias semillas:
  - accuracy: % de aciertos total
  - upsets_caught: de los partidos donde NO ganó el favorito, cuántos acertamos
  - fav_kept: de los partidos donde SÍ ganó el favorito, cuántos mantuvimos
Así se ve el trade-off: subir el riesgo captura más batacazos pero pierde favoritos.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.load import load_results  # noqa: E402
from src.features.build import build_training_features  # noqa: E402
from src.models.ensemble import Ensemble  # noqa: E402

CLASSES = np.array(["H", "D", "A"])
TRAIN_END = pd.Timestamp("2019-01-01")
VAL_END = pd.Timestamp("2022-06-01")
MAJORS = {"FIFA World Cup", "Copa América", "UEFA Euro", "African Cup of Nations",
          "AFC Asian Cup", "Gold Cup", "UEFA Nations League"}


def evaluate(proba, y, r, n_seeds=40):
    fav = proba.argmax(axis=1)
    actual = np.array([list(CLASSES).index(v) for v in y])
    is_upset = actual != fav
    accs, ups, favs = [], [], []
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        picks = fav.copy()
        take_random = rng.random(len(proba)) < r
        for i in np.where(take_random)[0]:
            picks[i] = rng.choice(3, p=proba[i])
        hit = picks == actual
        accs.append(hit.mean())
        ups.append(hit[is_upset].mean() if is_upset.any() else 0)
        favs.append(hit[~is_upset].mean() if (~is_upset).any() else 0)
    return np.mean(accs), np.mean(ups), np.mean(favs)


def run():
    res = load_results()
    X, _ = build_training_features(res)
    train = X[X["date"] < TRAIN_END]
    val = X[(X["date"] >= TRAIN_END) & (X["date"] < VAL_END)]
    test = X[(X["date"] >= VAL_END) & (X["tournament"].isin(MAJORS))].copy()

    ens = Ensemble().fit_base(train, train["result"].values)
    ens.fit_weights(val, val["result"].values)
    proba = ens.predict_proba(test)
    y = test["result"].values

    upset_rate = np.mean([list(CLASSES).index(v) != p for v, p in zip(y, proba.argmax(1))])
    print(f"Test: {len(y)} partidos de torneos mayores | tasa de batacazos: {upset_rate:.1%}\n")
    print(f"{'riesgo':>7}{'accuracy':>11}{'batacazos':>12}{'favoritos':>12}")
    print("-" * 42)
    for r in [0.0, 0.15, 0.30, 0.50, 0.75, 1.0]:
        acc, up, fav = evaluate(proba, y, r)
        tag = "  <- siempre favorito" if r == 0 else ("  <- puro azar" if r == 1 else "")
        print(f"{r:>7.2f}{acc:>10.1%}{up:>11.1%}{fav:>11.1%}{tag}")
    print("\nLectura: 'batacazos' = % de sorpresas acertadas; 'favoritos' = % de favoritos")
    print("mantenidos. Subir el riesgo sube batacazos pero baja favoritos y el acierto total.")


if __name__ == "__main__":
    run()
