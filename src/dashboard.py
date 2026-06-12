"""
Genera un dashboard HTML autocontenido (sin dependencias externas) con:
  - Probabilidades de título y de avance por ronda (simulación Monte Carlo).
  - Probabilidad de clasificar por grupo.
  - Predicciones de los próximos partidos.
  - Métricas de validación del modelo (si ya hay partidos jugados).

Uso:  .venv/bin/python src/dashboard.py   ->   reports/dashboard.html
"""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "predictions"
REPORTS = ROOT / "reports"

FLAGS = {  # banderas emoji para los participantes
    "Spain": "🇪🇸", "Argentina": "🇦🇷", "France": "🇫🇷", "England": "🏴", "Brazil": "🇧🇷",
    "Portugal": "🇵🇹", "Germany": "🇩🇪", "Netherlands": "🇳🇱", "Belgium": "🇧🇪", "Croatia": "🇭🇷",
    "Colombia": "🇨🇴", "Uruguay": "🇺🇾", "Morocco": "🇲🇦", "Japan": "🇯🇵", "Mexico": "🇲🇽",
    "United States": "🇺🇸", "Canada": "🇨🇦", "Ecuador": "🇪🇨", "Switzerland": "🇨🇭", "Norway": "🇳🇴",
    "Senegal": "🇸🇳", "Turkey": "🇹🇷", "Iran": "🇮🇷", "South Korea": "🇰🇷", "Australia": "🇦🇺",
    "Austria": "🇦🇹", "Sweden": "🇸🇪", "Egypt": "🇪🇬", "Ivory Coast": "🇨🇮", "Algeria": "🇩🇿",
    "Scotland": "🏴", "Paraguay": "🇵🇾", "Panama": "🇵🇦", "Uzbekistan": "🇺🇿", "DR Congo": "🇨🇩",
    "Iraq": "🇮🇶", "Jordan": "🇯🇴", "Qatar": "🇶🇦", "Saudi Arabia": "🇸🇦", "Tunisia": "🇹🇳",
    "Ghana": "🇬🇭", "Cape Verde": "🇨🇻", "Curaçao": "🇨🇼", "Haiti": "🇭🇹", "South Africa": "🇿🇦",
    "Bosnia and Herzegovina": "🇧🇦", "New Zealand": "🇳🇿", "Czech Republic": "🇨🇿",
}


def _flag(t: str) -> str:
    return FLAGS.get(t, "🏳")


def _bar(pct: float, color: str = "#2563eb", w: int = 180) -> str:
    px = int(round(pct / 100 * w))
    return (f'<span class="barwrap" style="width:{w}px">'
            f'<span class="bar" style="width:{px}px;background:{color}"></span></span>')


def build() -> Path:
    REPORTS.mkdir(exist_ok=True)
    parts = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # --- Título ---
    sim_path = PRED / "tournament_simulation.csv"
    title_html = ""
    if sim_path.exists():
        sim = pd.read_csv(sim_path)
        top = sim.head(16)
        rows = ""
        for _, r in top.iterrows():
            champ = r["Champion"] * 100
            rows += (f"<tr><td>{_flag(r['team'])} {r['team']}</td><td class='grp'>{r['group']}</td>"
                     f"<td class='num'>{champ:.1f}%</td><td>{_bar(champ, '#dc2626')}</td>"
                     f"<td class='num'>{r['Final']*100:.0f}%</td>"
                     f"<td class='num'>{r['SF']*100:.0f}%</td>"
                     f"<td class='num'>{r['QF']*100:.0f}%</td>"
                     f"<td class='num'>{r['R32']*100:.0f}%</td></tr>")
        title_html = f"""
        <h2>🏆 Probabilidad de título y avance</h2>
        <table>
          <tr><th>Selección</th><th>Gr.</th><th>Campeón</th><th></th>
              <th>Final</th><th>Semis</th><th>Cuartos</th><th>Clasifica</th></tr>
          {rows}
        </table>"""

        # --- Por grupo ---
        groups_html = "<h2>📊 Probabilidad de clasificar (top-2 + mejor 3º) por grupo</h2><div class='groups'>"
        for g in sorted(sim["group"].unique()):
            gteams = sim[sim["group"] == g].sort_values("R32", ascending=False)
            items = ""
            for _, r in gteams.iterrows():
                q = r["R32"] * 100
                items += (f"<div class='grow'><span>{_flag(r['team'])} {r['team']}</span>"
                          f"<span class='num'>{q:.0f}%</span>{_bar(q, '#16a34a', 90)}</div>")
            groups_html += f"<div class='gcard'><h3>Grupo {g}</h3>{items}</div>"
        groups_html += "</div>"
    else:
        title_html = "<p>Aún no hay simulación. Corre <code>src/simulate.py</code>.</p>"
        groups_html = ""

    # --- Próximos partidos ---
    up = PRED / "upcoming_predictions.csv"
    if not up.exists():
        up = PRED / "group_stage_predictions.csv"
    matches_html = ""
    if up.exists():
        m = pd.read_csv(up).head(24)
        rows = ""
        for _, r in m.iterrows():
            probs = [("L", r["p_home"]), ("E", r["p_draw"]), ("V", r["p_away"])]
            fav = max(probs, key=lambda x: x[1])
            rows += (f"<tr><td>{r['date']}</td>"
                     f"<td class='r'>{_flag(r['home_team'])} {r['home_team']}</td>"
                     f"<td class='vs'>{r.get('marcador_prob','')}</td>"
                     f"<td>{r['away_team']} {_flag(r['away_team'])}</td>"
                     f"<td class='num'>{r['p_home']*100:.0f}%</td>"
                     f"<td class='num'>{r['p_draw']*100:.0f}%</td>"
                     f"<td class='num'>{r['p_away']*100:.0f}%</td></tr>")
        matches_html = f"""
        <h2>⚽ Próximos partidos</h2>
        <table>
          <tr><th>Fecha</th><th>Local</th><th>~</th><th>Visita</th><th>L</th><th>E</th><th>V</th></tr>
          {rows}
        </table>"""

    # --- Validación ---
    scored = PRED / "scored_matches.csv"
    valid_html = ""
    if scored.exists():
        sc = pd.read_csv(scored)
        valid_html = f"<h2>✅ Validación: {len(sc)} partidos jugados contrastados</h2>"

    html = f"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mundial 2026 — Modelo predictivo</title>
<style>
  body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#0f172a;color:#e2e8f0}}
  .wrap{{max-width:1100px;margin:0 auto;padding:24px}}
  h1{{font-size:26px;margin:0 0 4px}} .sub{{color:#94a3b8;font-size:13px;margin-bottom:24px}}
  h2{{font-size:18px;margin:32px 0 12px;border-bottom:1px solid #334155;padding-bottom:6px}}
  table{{width:100%;border-collapse:collapse;font-size:14px}}
  th{{text-align:left;color:#94a3b8;font-weight:600;padding:6px 8px;font-size:12px}}
  td{{padding:6px 8px;border-top:1px solid #1e293b}}
  td.num{{text-align:right;font-variant-numeric:tabular-nums}}
  td.grp{{color:#94a3b8}} td.r{{text-align:right}} td.vs{{text-align:center;color:#64748b;font-size:12px}}
  .barwrap{{display:inline-block;height:10px;background:#1e293b;border-radius:5px;vertical-align:middle}}
  .bar{{display:block;height:10px;border-radius:5px}}
  .groups{{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:12px}}
  .gcard{{background:#1e293b;border-radius:10px;padding:12px}} .gcard h3{{margin:0 0 8px;font-size:14px}}
  .grow{{display:grid;grid-template-columns:1fr auto auto;gap:8px;align-items:center;font-size:13px;margin:4px 0}}
  .grow .num{{color:#94a3b8}} code{{background:#1e293b;padding:2px 6px;border-radius:4px}}
</style></head><body><div class="wrap">
  <h1>🌎 Mundial 2026 — Modelo predictivo</h1>
  <div class="sub">Ensemble Poisson · Elo · XGBoost sobre 49.000+ partidos · Generado {now}</div>
  {title_html}
  {valid_html}
  {matches_html}
  {groups_html}
</div></body></html>"""

    out = REPORTS / "dashboard.html"
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    p = build()
    print(f"Dashboard generado: {p}")
