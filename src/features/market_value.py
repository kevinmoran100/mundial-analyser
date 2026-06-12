"""
Integración del valor de mercado del plantel como ajuste de fuerza sobre el Elo.

Motivación: el Elo resume resultados pasados; el valor de mercado resume la calidad
ACTUAL del plantel (estrellas, recambio generacional, retiros, forma física implícita).
Aportan señal complementaria. Como no disponemos de valores históricos para entrenar
el modelo, integramos el valor como un AJUSTE bayesiano (shrinkage) del rating Elo
vigente, no como feature entrenada.

Método:
  1. Sobre las selecciones con valor conocido, regresar  elo ~ a + b·log(valor).
  2. value_implied_elo = a + b·log(valor)  → fuerza que "merece" el equipo por plantel.
  3. ajuste = beta · (value_implied_elo − elo_actual)   (beta ∈ [0,1], moderado).
  4. Equipos sin valor: ajuste = 0 (se quedan en Elo puro, sin sesgo).

Es un prior transparente, no un avance validado en backtest (no hay datos históricos
de valor). beta controla cuánto confiamos en el plantel vs. los resultados.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EXTERNAL = Path(__file__).resolve().parents[2] / "data" / "external"


def load_market_values() -> dict[str, float]:
    df = pd.read_csv(EXTERNAL / "market_values.csv")
    df = df.dropna(subset=["market_value_eur_m"])
    return dict(zip(df["team"], df["market_value_eur_m"].astype(float)))


def compute_adjustments(elo: dict[str, float], beta: float = 0.15) -> dict[str, float]:
    """
    Devuelve {equipo: ajuste_elo}. Solo no-cero para equipos con valor conocido.
    """
    values = load_market_values()
    teams = [t for t in values if t in elo]
    if len(teams) < 5:
        return {t: 0.0 for t in elo}

    x = np.log(np.array([values[t] for t in teams]))
    y = np.array([elo[t] for t in teams])
    b, a = np.polyfit(x, y, 1)  # y = b·x + a

    adj = {t: 0.0 for t in elo}
    for t in teams:
        implied = a + b * np.log(values[t])
        adj[t] = beta * (implied - elo[t])
    return adj


def apply_to_elo(elo_engine, beta: float = 0.15, verbose: bool = False) -> dict[str, float]:
    """
    Aplica el ajuste in-place al EloEngine (muta ratings de los equipos con valor) y
    devuelve el diccionario de ajustes. Usar tras entrenar y antes de predecir el Mundial.
    """
    adj = compute_adjustments(dict(elo_engine.ratings), beta=beta)
    for t, d in adj.items():
        if d != 0.0:
            elo_engine.ratings[t] = elo_engine.ratings.get(t, elo_engine.initial) + d
    if verbose:
        top = sorted(((t, d) for t, d in adj.items() if d != 0), key=lambda x: -abs(x[1]))[:12]
        print("Mayores ajustes por valor de mercado (Elo):")
        for t, d in top:
            print(f"  {t:24s} {d:+6.1f}")
    return adj


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.data.load import load_results
    from src.features.elo import compute_elo_history

    res = load_results()
    _, engine = compute_elo_history(res)
    print("Elo de muestra ANTES del ajuste:")
    for t in ["Norway", "Spain", "England", "Mexico", "Ghana"]:
        print(f"  {t:12s} {engine.get(t):.1f}")
    apply_to_elo(engine, beta=0.30, verbose=True)
    print("\nElo de muestra DESPUÉS del ajuste:")
    for t in ["Norway", "Spain", "England", "Mexico", "Ghana"]:
        print(f"  {t:12s} {engine.get(t):.1f}")
