"""
Constructor de features para el modelo. Una sola pasada cronológica que, partido a
partido, calcula el estado PRE-partido de cada selección (sin fuga de información) y
puede consultarse en cualquier momento para predecir fixtures futuros.

Variables generadas (todas as-of, anteriores al partido):
  Fuerza        : elo_home/away, elo_diff, elo_winprob_home
  Forma         : forma reciente ponderada por recencia (puntos/juego), GF/GA medios
  Ataque/Defensa: goles a favor/en contra medios (ventana reciente)
  Contexto      : neutral, anfitrión local/visita, altitud de sede, calor de sede
  Ritmo         : días de descanso, partidos en últimos 30 días (fatiga)
  Historia mutua: H2H (saldo del local frente al rival)
  Confederación : confederación de cada uno + flag mismo bloque
"""
from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.features.elo import EloEngine  # noqa: E402
from config.wc2026 import confederation, HOST_NATIONS, VENUES  # noqa: E402

FORM_WINDOW = 10          # nº de partidos recientes considerados para forma
FORM_HALFLIFE_DAYS = 365  # vida media del decaimiento por recencia
RECENT_GOALS_WINDOW = 15  # ventana para tasas de goles


def _decay_weight(days_ago: float, halflife: float = FORM_HALFLIFE_DAYS) -> float:
    return 0.5 ** (days_ago / halflife)


class FeatureBuilder:
    """Mantiene estado por selección y produce filas de features sin leakage."""

    def __init__(self) -> None:
        self.elo = EloEngine()
        self.history: dict[str, deque] = defaultdict(lambda: deque(maxlen=max(FORM_WINDOW, RECENT_GOALS_WINDOW)))
        self.last_date: dict[str, pd.Timestamp] = {}
        self.recent_dates: dict[str, deque] = defaultdict(lambda: deque(maxlen=20))
        self.h2h: dict[tuple, list] = defaultdict(list)  # (a,b) ordenado -> [puntos de a]

    # --- consultas as-of ----------------------------------------------------
    def _form(self, team: str, asof: pd.Timestamp) -> dict:
        h = self.history.get(team)
        if not h:
            return {"form_ppg": 1.0, "gf_avg": 1.0, "ga_avg": 1.0, "n_recent": 0}
        wsum = pts = gf = ga = 0.0
        for d, p, f, a in h:
            w = _decay_weight((asof - d).days)
            wsum += w
            pts += w * p
            gf += w * f
            ga += w * a
        if wsum == 0:
            return {"form_ppg": 1.0, "gf_avg": 1.0, "ga_avg": 1.0, "n_recent": len(h)}
        return {"form_ppg": pts / wsum, "gf_avg": gf / wsum, "ga_avg": ga / wsum, "n_recent": len(h)}

    def _rest_and_load(self, team: str, asof: pd.Timestamp) -> dict:
        last = self.last_date.get(team)
        rest = (asof - last).days if last is not None else 30
        load30 = sum(1 for d in self.recent_dates.get(team, ()) if 0 <= (asof - d).days <= 30)
        return {"rest_days": min(rest, 60), "load_30d": load30}

    def _h2h(self, home: str, away: str) -> dict:
        key = tuple(sorted((home, away)))
        rec = self.h2h.get(key, [])
        if not rec:
            return {"h2h_n": 0, "h2h_home_ppg": 1.5}
        # rec guarda puntos del equipo key[0]; ajustar a perspectiva del local
        pts_first = sum(rec) / len(rec)
        home_ppg = pts_first if home == key[0] else (3.0 - pts_first)
        return {"h2h_n": len(rec), "h2h_home_ppg": home_ppg}

    def features(self, home, away, date, neutral, venue_city) -> dict:
        """Features pre-partido para un enfrentamiento (no muta el estado)."""
        elo_h, elo_a = self.elo.get(home), self.elo.get(away)
        fh, fa = self._form(home, date), self._form(away, date)
        rh, ra = self._rest_and_load(home, date), self._rest_and_load(away, date)
        h2h = self._h2h(home, away)
        venue = VENUES.get(venue_city, {})
        heat_map = {"moderado": 0, "alto": 1, "extremo": 2}
        return {
            "elo_home": elo_h,
            "elo_away": elo_a,
            "elo_diff": elo_h - elo_a,
            "elo_winprob_home": self.elo.expected(elo_h, elo_a, neutral),
            "form_diff": fh["form_ppg"] - fa["form_ppg"],
            "form_home_ppg": fh["form_ppg"],
            "form_away_ppg": fa["form_ppg"],
            "gf_home": fh["gf_avg"], "ga_home": fh["ga_avg"],
            "gf_away": fa["gf_avg"], "ga_away": fa["ga_avg"],
            "attack_vs_defense_home": fh["gf_avg"] - fa["ga_avg"],
            "attack_vs_defense_away": fa["gf_avg"] - fh["ga_avg"],
            "neutral": int(neutral),
            "home_is_host": int(home in HOST_NATIONS),
            "away_is_host": int(away in HOST_NATIONS),
            "venue_altitude": venue.get("altitude_m", 0),
            "venue_heat": heat_map.get(venue.get("heat", "moderado"), 0),
            "rest_diff": rh["rest_days"] - ra["rest_days"],
            "load_diff": rh["load_30d"] - ra["load_30d"],
            "h2h_n": h2h["h2h_n"],
            "h2h_home_ppg": h2h["h2h_home_ppg"],
            "same_confed": int(confederation(home) == confederation(away)),
        }

    # --- actualización de estado -------------------------------------------
    def update(self, home, away, hs, as_, tournament, neutral, date) -> None:
        self.elo.update_match(home, away, hs, as_, tournament, neutral)
        ph = 3 if hs > as_ else (1 if hs == as_ else 0)
        pa = 3 if as_ > hs else (1 if as_ == hs else 0)
        self.history[home].append((date, ph, hs, as_))
        self.history[away].append((date, pa, as_, hs))
        self.last_date[home] = date
        self.last_date[away] = date
        self.recent_dates[home].append(date)
        self.recent_dates[away].append(date)
        key = tuple(sorted((home, away)))
        self.h2h[key].append(ph if home == key[0] else pa)


def build_training_features(results: pd.DataFrame) -> tuple[pd.DataFrame, FeatureBuilder]:
    """
    Devuelve (X, builder): un DataFrame con una fila de features por partido jugado
    (más columnas date/home_team/away_team/result/home_score/away_score), y el
    FeatureBuilder con el estado final (listo para predecir el Mundial).
    """
    fb = FeatureBuilder()
    rows = []
    for r in results.itertuples(index=False):
        feat = fb.features(r.home_team, r.away_team, r.date, r.neutral, r.city)
        feat.update({
            "date": r.date, "home_team": r.home_team, "away_team": r.away_team,
            "tournament": r.tournament, "result": r.result,
            "home_score": r.home_score, "away_score": r.away_score,
        })
        rows.append(feat)
        fb.update(r.home_team, r.away_team, r.home_score, r.away_score,
                  r.tournament, r.neutral, r.date)
    return pd.DataFrame(rows), fb


if __name__ == "__main__":
    from src.data.load import load_results
    res = load_results()
    X, fb = build_training_features(res)
    print(f"Filas de features: {len(X):,}  |  columnas: {X.shape[1]}")
    feat_cols = [c for c in X.columns if c not in
                 ("date", "home_team", "away_team", "tournament", "result", "home_score", "away_score")]
    print(f"\nVariables ({len(feat_cols)}): {feat_cols}")
    print("\nÚltimos 3 partidos jugados con features clave:")
    print(X[["date", "home_team", "away_team", "elo_diff", "form_diff", "h2h_home_ppg", "result"]].tail(3).to_string(index=False))
