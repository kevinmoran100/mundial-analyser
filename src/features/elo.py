"""
Motor de rating Elo para selecciones (World Football Elo).

Recorre todo el histórico cronológicamente y mantiene el rating de cada selección.
Para cada partido registra el Elo PRE-partido de ambos equipos (sin fuga de información),
de modo que sirve tanto como feature para el ML como modelo predictivo por sí mismo.

Fórmula:
    E_home = 1 / (1 + 10^(-(R_home + HA - R_away)/400))     (HA solo si no es neutral)
    R' = R + K * G * (S - E)
donde:
    S   = 1.0 / 0.5 / 0.0  (victoria/empate/derrota)
    G   = multiplicador por diferencia de goles
    K   = peso del partido según el torneo
"""
from __future__ import annotations

from dataclasses import dataclass, field
import pandas as pd

# Peso K según importancia del torneo (estilo eloratings.net).
K_BY_TOURNAMENT: dict[str, float] = {
    "FIFA World Cup": 60.0,
    "Copa América": 50.0,
    "UEFA Euro": 50.0,
    "African Cup of Nations": 50.0,
    "AFC Asian Cup": 50.0,
    "Gold Cup": 50.0,
    "Confederations Cup": 45.0,
    "UEFA Nations League": 40.0,
    "FIFA World Cup qualification": 40.0,
    "UEFA Euro qualification": 40.0,
    "Copa América qualification": 40.0,
    "African Cup of Nations qualification": 40.0,
    "AFC Asian Cup qualification": 40.0,
    "CONCACAF Nations League": 35.0,
    "Friendly": 20.0,
}
K_DEFAULT = 30.0  # otros torneos menores / regionales

HOME_ADVANTAGE = 65.0   # puntos Elo de ventaja de localía
INITIAL_RATING = 1500.0


def goal_diff_multiplier(goal_diff: int) -> float:
    """Multiplicador G por margen de goles (World Football Elo)."""
    gd = abs(goal_diff)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11 + gd) / 8.0


def k_factor(tournament: str) -> float:
    return K_BY_TOURNAMENT.get(tournament, K_DEFAULT)


@dataclass
class EloEngine:
    ratings: dict[str, float] = field(default_factory=dict)
    home_advantage: float = HOME_ADVANTAGE
    initial: float = INITIAL_RATING

    def get(self, team: str) -> float:
        return self.ratings.get(team, self.initial)

    def expected(self, r_home: float, r_away: float, neutral: bool) -> float:
        ha = 0.0 if neutral else self.home_advantage
        return 1.0 / (1.0 + 10 ** (-(r_home + ha - r_away) / 400.0))

    def update_match(self, home, away, home_score, away_score, tournament, neutral) -> tuple[float, float]:
        """Aplica un partido. Devuelve (elo_pre_home, elo_pre_away)."""
        r_home, r_away = self.get(home), self.get(away)
        e_home = self.expected(r_home, r_away, neutral)
        if home_score > away_score:
            s_home = 1.0
        elif home_score < away_score:
            s_home = 0.0
        else:
            s_home = 0.5
        k = k_factor(tournament)
        g = goal_diff_multiplier(home_score - away_score)
        delta = k * g * (s_home - e_home)
        self.ratings[home] = r_home + delta
        self.ratings[away] = r_away - delta
        return r_home, r_away


def compute_elo_history(results: pd.DataFrame) -> pd.DataFrame:
    """
    Recorre los partidos jugados (ordenados por fecha) y devuelve el mismo DataFrame
    con columnas añadidas: elo_home_pre, elo_away_pre, elo_diff (pre-partido) y
    win_prob_home (Elo) para uso como feature y backtest.
    """
    engine = EloEngine()
    eh, ea, wp = [], [], []
    for row in results.itertuples(index=False):
        r_home, r_away = engine.get(row.home_team), engine.get(row.away_team)
        eh.append(r_home)
        ea.append(r_away)
        wp.append(engine.expected(r_home, r_away, row.neutral))
        engine.update_match(
            row.home_team, row.away_team, row.home_score, row.away_score,
            row.tournament, row.neutral,
        )
    out = results.copy()
    out["elo_home_pre"] = eh
    out["elo_away_pre"] = ea
    out["elo_diff"] = out["elo_home_pre"] - out["elo_away_pre"]
    out["elo_winprob_home"] = wp
    return out, engine


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.data.load import load_results
    from config.wc2026 import PARTICIPANTS

    res = load_results()
    res_elo, engine = compute_elo_history(res)
    print(f"Partidos procesados: {len(res_elo):,}")
    print("\n=== Ranking Elo actual (selecciones del Mundial 2026) ===")
    ranking = sorted(
        ((t, engine.get(t)) for t in PARTICIPANTS), key=lambda x: -x[1]
    )
    for i, (team, r) in enumerate(ranking, 1):
        print(f"{i:2d}. {team:28s} {r:7.1f}")
