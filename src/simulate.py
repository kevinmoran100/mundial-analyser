"""
Simulador Monte Carlo del Mundial 2026 (48 equipos / 32 a eliminatorias).

- Fase de grupos: 12 grupos oficiales (A-L), marcadores muestreados del modelo Poisson.
  Posiciones: puntos -> dif. de gol -> goles a favor -> azar.
- Clasifican: 1º y 2º de cada grupo (24) + los 8 mejores terceros (de 12).
- Eliminatorias: CUADRO OFICIAL de FIFA (src/bracket.py): emparejamientos R32 por
  posición de grupo, asignación de terceros respetando elegibilidad, y árbol oficial
  hasta la final. En empate de KO se resuelve por moneda ponderada por Elo (penales).
- N simulaciones -> probabilidad por equipo de ganar grupo, clasificar y alcanzar
  octavos / cuartos / semis / final / título.

Opcional: market_value_beta>0 ajusta el Elo por valor de mercado del plantel.
Nota: las fuerzas se tratan estáticas durante el torneo.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.load import load_all_group_matches  # noqa: E402
from src.predict import train_production_ensemble, features_for_fixtures  # noqa: E402
from src import bracket  # noqa: E402
from config.wc2026 import PARTICIPANTS, OFFICIAL_GROUPS, TEAM_GROUP  # noqa: E402

ROUNDS = ["R32", "R16", "QF", "SF", "Final", "Champion"]


def _neutral_lambda_lookup(ens, fb) -> dict:
    pairs = [(h, a) for h in PARTICIPANTS for a in PARTICIPANTS if h != a]
    fx = pd.DataFrame([{
        "home_team": h, "away_team": a,
        "date": pd.Timestamp("2026-06-15"), "neutral": True, "city": "Santa Clara",
    } for h, a in pairs])
    X = features_for_fixtures(fb, fx)
    lam_h, lam_a = ens.models["poisson"].expected_goals(X)
    return {(h, a): (float(lam_h[i]), float(lam_a[i])) for i, (h, a) in enumerate(pairs)}


def _group_match_lambdas(ens, fb, matches) -> dict:
    """
    {letra_grupo: [(home, away, lam_h, lam_a, played, ah, aa), ...]} con los 6 partidos
    de cada grupo. Los ya jugados llevan played=True y su marcador real fijo.
    """
    X = features_for_fixtures(fb, matches)
    lam_h, lam_a = ens.models["poisson"].expected_goals(X)
    by_group: dict[str, list] = defaultdict(list)
    for i, r in enumerate(matches.itertuples(index=False)):
        g = TEAM_GROUP.get(r.home_team)
        played = bool(getattr(r, "played", False))
        ah = int(r.home_score) if played else 0
        aa = int(r.away_score) if played else 0
        by_group[g].append((r.home_team, r.away_team, float(lam_h[i]), float(lam_a[i]), played, ah, aa))
    return by_group


def simulate(n_sims: int = 10000, seed: int = 7, market_value_beta: float = 0.0,
             ens=None, fb=None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if ens is None or fb is None:
        ens, fb, _ = train_production_ensemble(market_value_beta=market_value_beta)
    matches = load_all_group_matches()
    elo_final = {t: fb.elo.get(t) for t in PARTICIPANTS}

    gml = _group_match_lambdas(ens, fb, matches)
    nlam = _neutral_lambda_lookup(ens, fb)

    counters = {r: defaultdict(int) for r in ROUNDS}
    win_group = defaultdict(int)

    def ko_winner(a, b):
        lh, la = nlam[(a, b)]
        ha, hb = rng.poisson(lh), rng.poisson(la)
        if ha > hb:
            return a
        if hb > ha:
            return b
        pa = 1.0 / (1.0 + 10 ** (-(elo_final[a] - elo_final[b]) / 400.0))
        return a if rng.random() < pa else b

    def sim_group(matches):
        teams = OFFICIAL_GROUPS[TEAM_GROUP[matches[0][0]]]
        tab = {t: [0, 0, 0] for t in teams}  # [pts, gd, gf]
        for h, a, lh, la, played, ah, aa in matches:
            if played:
                hs, as_ = ah, aa  # resultado real fijo
            else:
                hs, as_ = rng.poisson(lh), rng.poisson(la)
            tab[h][1] += hs - as_; tab[h][2] += hs
            tab[a][1] += as_ - hs; tab[a][2] += as_
            if hs > as_:
                tab[h][0] += 3
            elif as_ > hs:
                tab[a][0] += 3
            else:
                tab[h][0] += 1; tab[a][0] += 1
        ranked = sorted(teams, key=lambda t: (tab[t][0], tab[t][1], tab[t][2], rng.random()), reverse=True)
        return ranked, tab

    for _ in range(n_sims):
        winners_pos: dict[str, dict] = {}  # letra -> {"W":team,"R":team,"3":(team,pts,gd,gf)}
        thirds = []
        for g, matches in gml.items():
            ranked, tab = sim_group(matches)
            winners_pos[g] = {"W": ranked[0], "R": ranked[1], "3": ranked[2]}
            win_group[ranked[0]] += 1
            thirds.append((g, ranked[2], tab[ranked[2]][0], tab[ranked[2]][1], tab[ranked[2]][2]))

        # 8 mejores terceros
        thirds.sort(key=lambda x: (x[2], x[3], x[4], rng.random()), reverse=True)
        best8 = thirds[:8]
        third_groups = [t[0] for t in best8]
        third_team_of_group = {t[0]: t[1] for t in best8}

        # clasificados (32)
        for g in OFFICIAL_GROUPS:
            counters["R32"][winners_pos[g]["W"]] += 1
            counters["R32"][winners_pos[g]["R"]] += 1
        for t in third_team_of_group.values():
            counters["R32"][t] += 1

        # asignación de terceros a slots (cuadro oficial)
        slot_to_group = bracket.assign_thirds(third_groups)

        def resolve(spec):
            kind, val = spec
            if kind == "W":
                return winners_pos[val]["W"]
            if kind == "R":
                return winners_pos[val]["R"]
            return None  # los '3' se resuelven por slot abajo

        # R32: resolver equipos y jugar
        match_winner: dict[int, str] = {}
        for m, home_spec, away_spec in bracket.R32:
            home = resolve(home_spec) if home_spec[0] != "3" else third_team_of_group[slot_to_group[m]]
            away = resolve(away_spec) if away_spec[0] != "3" else third_team_of_group[slot_to_group[m]]
            w = ko_winner(home, away)
            match_winner[m] = w
            counters[bracket.ROUND_REACHED[m]][w] += 1

        # resto del árbol (89 -> 104)
        for m in sorted(bracket.TREE):
            f1, f2 = bracket.TREE[m]
            w = ko_winner(match_winner[f1], match_winner[f2])
            match_winner[m] = w
            counters[bracket.ROUND_REACHED[m]][w] += 1

    rows = []
    for t in PARTICIPANTS:
        row = {"team": t, "group": TEAM_GROUP[t], "elo": round(elo_final[t], 0),
               "win_group": win_group[t] / n_sims}
        for r in ROUNDS:
            row[r] = counters[r][t] / n_sims
        rows.append(row)
    return pd.DataFrame(rows).sort_values("Champion", ascending=False).reset_index(drop=True)


def main(n_sims: int = 10000, market_value_beta: float = 0.0):
    df = simulate(n_sims=n_sims, market_value_beta=market_value_beta)
    pd.set_option("display.width", 240)
    tag = f" (ajuste valor mercado β={market_value_beta})" if market_value_beta else ""
    print(f"\n=== Probabilidades Mundial 2026 — {n_sims:,} simulaciones{tag} ===\n")
    show = df.copy()
    for c in ["win_group"] + ROUNDS:
        show[c] = (show[c] * 100).round(1)
    print(show.head(24).to_string(index=False))
    out = Path(__file__).resolve().parents[1] / "predictions" / "tournament_simulation.csv"
    df.to_csv(out, index=False)
    print(f"\nGuardado: {out}")


if __name__ == "__main__":
    import sys as _s
    n = int(_s.argv[1]) if len(_s.argv) > 1 else 10000
    beta = float(_s.argv[2]) if len(_s.argv) > 2 else 0.0
    main(n, beta)
