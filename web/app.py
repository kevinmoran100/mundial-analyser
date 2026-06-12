"""
Panel web interactivo del Mundial 2026.

- Muestra los 72 partidos de fase de grupos con marcador predicho (goles esperados +
  top-3 marcadores) y probabilidades L/E/V, agrupados por grupo, con la tabla de posiciones.
- Permite registrar el resultado REAL de cada partido.
- Botón "Recalcular": reentrena el modelo con los resultados reales y actualiza todas
  las predicciones, posiciones y probabilidades del torneo.

Arranque:  .venv/bin/python web/app.py   ->   http://127.0.0.1:5000
"""
from __future__ import annotations

import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request, send_file, Response

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.load import load_all_group_matches, MANUAL, load_manual_results  # noqa: E402
from src.predict import train_production_ensemble, features_for_fixtures  # noqa: E402
from src.simulate import simulate  # noqa: E402
from config.wc2026 import OFFICIAL_GROUPS, TEAM_GROUP  # noqa: E402

app = Flask(__name__)
_STATE: dict | None = None
_LOCK = threading.Lock()
SIM_N = 3000  # simulaciones para las odds del panel (rápido en cada recálculo)

# Login opcional por contraseña: si APP_PASSWORD está seteada, se exige (usuario libre).
APP_PASSWORD = os.environ.get("APP_PASSWORD")


@app.before_request
def _require_auth():
    if not APP_PASSWORD:
        return None
    auth = request.authorization
    if auth is None or auth.password != APP_PASSWORD:
        return Response("Acceso restringido", 401,
                        {"WWW-Authenticate": 'Basic realm="Mundial 2026"'})
    return None


def _standings(matches: pd.DataFrame, teams: list[str]) -> list[dict]:
    tab = {t: {"team": t, "pj": 0, "pts": 0, "gf": 0, "gc": 0, "dg": 0} for t in teams}
    for r in matches[matches["played"]].itertuples(index=False):
        h, a, hs, as_ = r.home_team, r.away_team, int(r.home_score), int(r.away_score)
        for t, gf, gc in ((h, hs, as_), (a, as_, hs)):
            tab[t]["pj"] += 1; tab[t]["gf"] += gf; tab[t]["gc"] += gc; tab[t]["dg"] += gf - gc
        if hs > as_:
            tab[h]["pts"] += 3
        elif as_ > hs:
            tab[a]["pts"] += 3
        else:
            tab[h]["pts"] += 1; tab[a]["pts"] += 1
    return sorted(tab.values(), key=lambda x: (x["pts"], x["dg"], x["gf"]), reverse=True)


def build_state() -> dict:
    ens, fb, _ = train_production_ensemble()
    matches = load_all_group_matches()

    X = features_for_fixtures(fb, matches)
    proba = ens.predict_proba(X)
    poisson = ens.models["poisson"]
    scor = poisson.predict_scoreline(X)
    tops = poisson.top_scorelines(X, n=3)
    sbo = poisson.scoreline_by_outcome(X)

    groups = {}
    for g, teams in OFFICIAL_GROUPS.items():
        gmask = matches["group"] == g
        gm = matches[gmask].reset_index(drop=True)
        idxs = matches.index[gmask].tolist()
        ml = []
        for k, r in zip(idxs, gm.itertuples(index=False)):
            ml.append({
                "date": str(pd.to_datetime(r.date).date()),
                "home_team": r.home_team, "away_team": r.away_team,
                "played": bool(r.played),
                "actual_home": int(r.home_score) if r.played else None,
                "actual_away": int(r.away_score) if r.played else None,
                "p_home": round(float(proba[k, 0]), 3),
                "p_draw": round(float(proba[k, 1]), 3),
                "p_away": round(float(proba[k, 2]), 3),
                "lambda_home": round(scor[k]["lambda_home"], 2),
                "lambda_away": round(scor[k]["lambda_away"], 2),
                "scoreline": f'{scor[k]["most_likely_score"][0]}-{scor[k]["most_likely_score"][1]}',
                "top": tops[k],
                "score_by_outcome": sbo[k],
            })
        groups[g] = {"teams": teams, "standings": _standings(gm, teams), "matches": ml}

    odds = simulate(n_sims=SIM_N, ens=ens, fb=fb)
    odds_list = [{
        "team": r.team, "group": r.group, "elo": int(r.elo),
        "champion": round(r.Champion, 4), "final": round(r.Final, 4),
        "sf": round(r.SF, 4), "qf": round(r.QF, 4), "r16": round(r.R16, 4),
        "r32": round(r.R32, 4), "win_group": round(r.win_group, 4),
    } for r in odds.itertuples(index=False)]

    n_played = int(matches["played"].sum())
    return {
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "n_played": n_played, "n_total": len(matches),
        "groups": groups, "odds": odds_list,
    }


def get_state() -> dict:
    global _STATE
    if _STATE is None:
        with _LOCK:
            if _STATE is None:
                _STATE = build_state()
    return _STATE


@app.route("/")
def index():
    return send_file(ROOT / "web" / "index.html")


@app.route("/api/state")
def api_state():
    return jsonify(get_state())


@app.route("/api/result", methods=["POST"])
def api_result():
    d = request.get_json(force=True)
    home, away = d["home_team"], d["away_team"]
    df = load_manual_results()
    df = df[~((df["home_team"] == home) & (df["away_team"] == away))]
    if d.get("home_score") is not None and d.get("away_score") is not None:
        row = pd.DataFrame([{
            "date": d.get("date", ""), "home_team": home, "away_team": away,
            "home_score": int(d["home_score"]), "away_score": int(d["away_score"]),
        }])
        df = pd.concat([df, row], ignore_index=True)
    MANUAL.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANUAL, index=False)
    return jsonify({"ok": True, "saved": len(df)})


@app.route("/api/rerun", methods=["POST"])
def api_rerun():
    global _STATE
    with _LOCK:
        _STATE = build_state()
    return jsonify(_STATE)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5055))
    print("Entrenando modelo inicial (puede tardar ~20s)...")
    get_state()
    print(f"Listo. Abre  http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
