"""
Carga y limpieza del histórico de partidos internacionales (martj42/international_results).

Expone:
- load_results(): DataFrame de todos los partidos jugados (con goles), limpio y tipado.
- load_fixtures_wc2026(): los 72 partidos de fase de grupos del Mundial 2026 (sin jugar).
- derive_groups(): deriva los 12 grupos a partir de los emparejamientos de fase de grupos.

Armoniza nombres de selecciones que cambiaron de denominación para dar continuidad
histórica al rating (Elo). Solo se mapean sucesiones aceptadas por FIFA / uso común.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.wc2026 import TEAM_GROUP  # noqa: E402

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
# Los resultados ingresados se guardan en DATA_DIR (disco persistente en producción).
# Por defecto, en la carpeta data/ del repo (comportamiento local sin cambios).
DATA_DIR = Path(os.environ.get("DATA_DIR", str(Path(__file__).resolve().parents[2] / "data")))
MANUAL = DATA_DIR / "manual_results.csv"

# Sucesión histórica de selecciones -> nombre moderno (continuidad de rating).
# Conservador: solo sucesores claros relevantes para el set de participantes y rivales fuertes.
NAME_HARMONIZATION: dict[str, str] = {
    "West Germany": "Germany",
    "Czechoslovakia": "Czech Republic",
    "Zaïre": "DR Congo",
    "Zaire": "DR Congo",
    "Congo DR": "DR Congo",
    "Soviet Union": "Russia",
    "Yugoslavia": "Serbia",
    "Serbia and Montenegro": "Serbia",
    "FR Yugoslavia": "Serbia",
}


def _harmonize(s: pd.Series) -> pd.Series:
    return s.replace(NAME_HARMONIZATION)


def load_manual_results() -> pd.DataFrame:
    """Resultados reales ingresados por el usuario (panel web). Vacío si no existe."""
    cols = ["date", "home_team", "away_team", "home_score", "away_score"]
    if not MANUAL.exists():
        return pd.DataFrame(columns=cols)
    m = pd.read_csv(MANUAL)
    if m.empty:
        return pd.DataFrame(columns=cols)
    m = m.dropna(subset=["home_score", "away_score"])
    m["home_team"] = _harmonize(m["home_team"])
    m["away_team"] = _harmonize(m["away_team"])
    return m


def _apply_manual(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica los resultados reales ingresados. El resultado manual SIEMPRE prevalece:
    sobrescribe el partido del Mundial 2026 que coincida por equipos (esté vacío o ya
    cargado por la fuente base), evitando duplicados. Si el partido no existe en absoluto
    (p.ej. una eliminatoria nueva), lo añade como partido jugado.
    """
    manual = load_manual_results()
    if manual.empty:
        return df
    df = df.copy()
    is_wc26 = (df["tournament"] == "FIFA World Cup") & (df["date"].dt.year == 2026)
    new_rows = []
    for r in manual.itertuples(index=False):
        mask = is_wc26 & (df["home_team"] == r.home_team) & (df["away_team"] == r.away_team)
        if mask.any():
            df.loc[mask, "home_score"] = float(r.home_score)
            df.loc[mask, "away_score"] = float(r.away_score)
        else:
            new_rows.append({
                "date": pd.to_datetime(r.date), "home_team": r.home_team,
                "away_team": r.away_team, "home_score": float(r.home_score),
                "away_score": float(r.away_score), "tournament": "FIFA World Cup",
                "city": "", "country": "United States", "neutral": True,
            })
    if new_rows:
        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    # red de seguridad: sin partidos WC2026 duplicados por (local, visita)
    wc = (df["tournament"] == "FIFA World Cup") & (df["date"].dt.year == 2026)
    df = pd.concat([
        df[~wc],
        df[wc].drop_duplicates(subset=["home_team", "away_team"], keep="last"),
    ]).sort_values("date").reset_index(drop=True)
    return df


def _read_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW / "results.csv", parse_dates=["date"])
    df["home_team"] = _harmonize(df["home_team"])
    df["away_team"] = _harmonize(df["away_team"])
    # neutral viene como texto TRUE/FALSE
    df["neutral"] = df["neutral"].astype(str).str.upper().eq("TRUE")
    return _apply_manual(df)


def load_results() -> pd.DataFrame:
    """Partidos efectivamente jugados (con marcador), ordenados por fecha."""
    df = _read_raw()
    played = df.dropna(subset=["home_score", "away_score"]).copy()
    played["home_score"] = played["home_score"].astype(int)
    played["away_score"] = played["away_score"].astype(int)
    played["goal_diff"] = played["home_score"] - played["away_score"]
    # resultado desde la perspectiva del local: H/D/A
    played["result"] = "D"
    played.loc[played["goal_diff"] > 0, "result"] = "H"
    played.loc[played["goal_diff"] < 0, "result"] = "A"
    return played.sort_values("date").reset_index(drop=True)


def load_fixtures_wc2026() -> pd.DataFrame:
    """Fixtures de fase de grupos del Mundial 2026 (partidos sin jugar, marcador NA)."""
    df = _read_raw()
    fx = df[(df["tournament"] == "FIFA World Cup") & (df["date"].dt.year == 2026)].copy()
    fx = fx[fx["home_score"].isna()]  # solo no jugados
    return fx.sort_values("date").reset_index(drop=True)


def load_all_group_matches() -> pd.DataFrame:
    """
    Los 72 partidos de fase de grupos del Mundial 2026 (jugados y por jugar), con su
    letra de grupo y marcador (NaN si aún no se juega). Incluye resultados reales ya
    ingresados/actualizados. Sirve para el panel y para fijar resultados en el simulador.
    """
    df = _read_raw()
    wc = df[(df["tournament"] == "FIFA World Cup") & (df["date"].dt.year == 2026)].copy()
    wc["group"] = wc["home_team"].map(TEAM_GROUP)
    same_group = wc.apply(
        lambda r: TEAM_GROUP.get(r["home_team"]) is not None
        and TEAM_GROUP.get(r["home_team"]) == TEAM_GROUP.get(r["away_team"]), axis=1)
    wc = wc[same_group]
    wc["played"] = wc["home_score"].notna()
    return wc.sort_values(["date", "group"]).reset_index(drop=True)


def derive_groups(fixtures: pd.DataFrame | None = None) -> dict[str, list[str]]:
    """
    Deriva los 12 grupos a partir de los emparejamientos: en fase de grupos cada equipo
    juega contra los otros 3 de su grupo, formando 12 cliques de 4 equipos.

    Devuelve {"Grupo 1": [equipos...], ...} etiquetando los grupos por orden alfabético
    de su primer equipo (orden estable; las letras oficiales A-L se asignan en config si
    se desea). Se valida que cada componente tenga exactamente 4 equipos.
    """
    if fixtures is None:
        fixtures = load_fixtures_wc2026()

    # grafo de adyacencia equipo<->equipo
    adj: dict[str, set[str]] = {}
    for _, row in fixtures.iterrows():
        h, a = row["home_team"], row["away_team"]
        adj.setdefault(h, set()).add(a)
        adj.setdefault(a, set()).add(h)

    seen: set[str] = set()
    groups: list[list[str]] = []
    for team in adj:
        if team in seen:
            continue
        # BFS del componente conexo
        comp, stack = set(), [team]
        while stack:
            t = stack.pop()
            if t in comp:
                continue
            comp.add(t)
            stack.extend(adj[t] - comp)
        seen |= comp
        groups.append(sorted(comp))

    groups.sort(key=lambda g: g[0])
    result = {}
    for i, g in enumerate(groups):
        if len(g) != 4:
            raise ValueError(f"Grupo derivado con {len(g)} equipos (esperado 4): {g}")
        result[f"Grupo {i + 1}"] = g
    return result


if __name__ == "__main__":
    res = load_results()
    fx = load_fixtures_wc2026()
    groups = derive_groups(fx)
    print(f"Partidos jugados: {len(res):,}  ({res['date'].min().date()} -> {res['date'].max().date()})")
    print(f"Fixtures WC2026 (fase grupos): {len(fx)}")
    print(f"Grupos derivados: {len(groups)}")
    for name, teams in groups.items():
        print(f"  {name}: {', '.join(teams)}")
