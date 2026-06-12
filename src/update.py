"""
Orquestador de actualización diaria durante el Mundial 2026.

Flujo:
  1. Descarga los resultados más recientes (incluye partidos ya jugados del Mundial).
  2. Reentrena el ensemble con toda la historia actualizada.
  3. Registra (snapshot) las predicciones de los partidos aún por jugar.
  4. Puntúa los partidos ya jugados contra las predicciones previas y reporta desempeño.

Uso:  .venv/bin/python src/update.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import download  # noqa: E402
from src.data.load import load_results, load_fixtures_wc2026  # noqa: E402
from src.predict import train_production_ensemble, features_for_fixtures, predict_fixtures  # noqa: E402
from src.evaluation import track  # noqa: E402


def main(refresh: bool = True):
    if refresh:
        print("1) Actualizando datos...")
        download.download()

    print("\n2) Reentrenando ensemble con la historia actualizada...")
    ens, fb, _ = train_production_ensemble()
    print(f"   Pesos: {ens.weights_report()}")

    print("\n3) Prediciendo y registrando los partidos por jugar...")
    fixtures = load_fixtures_wc2026()  # solo no jugados (marcador NA)
    if fixtures.empty:
        print("   No quedan fixtures por jugar (o ya tienen resultado).")
    else:
        Xfx = features_for_fixtures(fb, fixtures)
        pred = predict_fixtures(ens, Xfx)
        pred.to_csv(Path(__file__).resolve().parents[1] / "predictions" / "upcoming_predictions.csv", index=False)
        track.log_predictions(pred)

    print("\n4) Validando contra resultados ya jugados...")
    results = load_results()
    scored = track.score_played(results)
    if scored is not None:
        track.report(scored)
        scored.to_csv(Path(__file__).resolve().parents[1] / "predictions" / "scored_matches.csv", index=False)


if __name__ == "__main__":
    main()
