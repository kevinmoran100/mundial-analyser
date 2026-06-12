"""
Seguimiento y validación continua del modelo durante el Mundial.

Guarda un log de predicciones PRE-partido (con fecha de snapshot) y, conforme se
juegan los partidos, las contrasta con el resultado real para medir el desempeño
(log-loss, Brier, RPS, accuracy y calibración) acumulado del torneo.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.evaluation import metrics  # noqa: E402

PRED_DIR = Path(__file__).resolve().parents[2] / "predictions"
LOG = PRED_DIR / "predictions_log.csv"


def log_predictions(pred: pd.DataFrame) -> None:
    """Anexa al log las predicciones actuales con un sello de snapshot (UTC)."""
    snap = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    rows = pred.copy()
    rows["snapshot"] = snap
    cols = ["snapshot", "date", "home_team", "away_team",
            "p_home", "p_draw", "p_away", "lambda_home", "lambda_away"]
    rows = rows[cols]
    if LOG.exists():
        prev = pd.read_csv(LOG)
        rows = pd.concat([prev, rows], ignore_index=True)
    rows.to_csv(LOG, index=False)
    print(f"Log actualizado: {len(rows)} filas ({snap}).")


def score_played(results: pd.DataFrame) -> pd.DataFrame | None:
    """
    Cruza los partidos del Mundial 2026 ya jugados con la predicción PRE-partido más
    reciente (snapshot anterior a la fecha del partido) y calcula su resultado real.
    Devuelve un DataFrame con probabilidades y outcome, o None si no hay datos.
    """
    if not LOG.exists():
        print("Aún no hay log de predicciones.")
        return None
    log = pd.read_csv(LOG, parse_dates=["date", "snapshot"])

    played = results[(results["tournament"] == "FIFA World Cup")
                     & (results["date"].dt.year == 2026)].dropna(subset=["home_score"])
    if played.empty:
        print("Todavía no se ha jugado ningún partido del Mundial 2026.")
        return None

    rows = []
    for r in played.itertuples(index=False):
        cand = log[(log["home_team"] == r.home_team) & (log["away_team"] == r.away_team)
                   & (log["snapshot"] <= r.date + pd.Timedelta(days=1))]
        if cand.empty:
            continue
        p = cand.sort_values("snapshot").iloc[-1]  # snapshot más reciente pre-partido
        outcome = "H" if r.home_score > r.away_score else ("A" if r.home_score < r.away_score else "D")
        rows.append({
            "date": r.date, "home_team": r.home_team, "away_team": r.away_team,
            "score": f"{int(r.home_score)}-{int(r.away_score)}", "outcome": outcome,
            "p_home": p.p_home, "p_draw": p.p_draw, "p_away": p.p_away,
        })
    if not rows:
        print("Partidos jugados, pero sin predicción previa registrada para cruzar.")
        return None
    return pd.DataFrame(rows)


def report(scored: pd.DataFrame) -> None:
    proba = scored[["p_home", "p_draw", "p_away"]].values
    y = scored["outcome"].values
    s = metrics.summary(y, proba)
    print(f"\n=== Desempeño del modelo en el Mundial 2026 ({s['n']} partidos jugados) ===")
    print(f"  log-loss : {s['log_loss']}")
    print(f"  Brier    : {s['brier']}")
    print(f"  RPS      : {s['rps']}")
    print(f"  accuracy : {s['accuracy']}  (favorito acertado)")
    base = metrics.baseline_proba(["H"] * 49 + ["D"] * 27 + ["A"] * 24, len(y))  # ~freqs históricas
    print(f"  vs baseline log-loss: {metrics.log_loss(y, base):.4f}")
    print("\n  Detalle:")
    for _, r in scored.iterrows():
        pr = {"H": r.p_home, "D": r.p_draw, "A": r.p_away}
        hit = "OK " if max(pr, key=pr.get) == r.outcome else "  x"
        print(f"   {hit} {r.date.date()} {r.home_team} {r.score} {r.away_team}  "
              f"(L{r.p_home:.0%}/E{r.p_draw:.0%}/V{r.p_away:.0%})")
