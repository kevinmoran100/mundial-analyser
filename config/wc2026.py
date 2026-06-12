"""
Configuración del Mundial 2026 (48 selecciones, 12 grupos de 4).

Contiene:
- Las 48 selecciones participantes y su confederación.
- Naciones anfitrionas (factor localía).
- Datos de las 16 sedes: coordenadas, altitud y clima (factores de viaje/calor/altura).
- Utilidades para derivar los grupos a partir de los fixtures.

Los nombres de selección usan la convención del dataset martj42/international_results
(ej. "United States", "South Korea", "Ivory Coast"). Mantener consistencia con esa fuente.
"""
from __future__ import annotations

# --- Selecciones participantes por confederación -----------------------------
CONFEDERATIONS: dict[str, list[str]] = {
    "UEFA": [
        "Austria", "Belgium", "Bosnia and Herzegovina", "Croatia", "Czech Republic",
        "England", "France", "Germany", "Netherlands", "Norway", "Portugal",
        "Scotland", "Spain", "Sweden", "Switzerland", "Turkey",
    ],
    "CONMEBOL": [
        "Argentina", "Brazil", "Colombia", "Ecuador", "Paraguay", "Uruguay",
    ],
    "CONCACAF": [
        "Canada", "Curaçao", "Haiti", "Mexico", "Panama", "United States",
    ],
    "CAF": [
        "Algeria", "Cape Verde", "DR Congo", "Egypt", "Ghana", "Ivory Coast",
        "Morocco", "Senegal", "South Africa", "Tunisia",
    ],
    "AFC": [
        "Australia", "Iran", "Iraq", "Japan", "Jordan", "Qatar",
        "Saudi Arabia", "South Korea", "Uzbekistan",
    ],
    "OFC": [
        "New Zealand",
    ],
}

# Mapa inverso selección -> confederación
TEAM_CONFEDERATION: dict[str, str] = {
    team: conf for conf, teams in CONFEDERATIONS.items() for team in teams
}

PARTICIPANTS: list[str] = sorted(TEAM_CONFEDERATION.keys())

HOST_NATIONS: set[str] = {"United States", "Mexico", "Canada"}

# --- Grupos oficiales A-L (sorteo del 5-dic-2025) ----------------------------
# Nombres en convención del dataset (Czechia=Czech Republic, Türkiye=Turkey).
OFFICIAL_GROUPS: dict[str, list[str]] = {
    "A": ["Mexico", "South Korea", "Czech Republic", "South Africa"],
    "B": ["Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["United States", "Paraguay", "Australia", "Turkey"],
    "E": ["Germany", "Curaçao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}
TEAM_GROUP: dict[str, str] = {t: g for g, teams in OFFICIAL_GROUPS.items() for t in teams}

# --- Sedes: (lat, lon, altitud_m, pais, clima_junio) -------------------------
# La altitud y el clima de junio/julio son factores reales: Ciudad de México y
# Guadalajara (Zapopan) en altura; Dallas/Houston/Miami/Monterrey con calor extremo.
VENUES: dict[str, dict] = {
    "Mexico City":     {"lat": 19.30, "lon": -99.15, "altitude_m": 2240, "country": "Mexico",         "heat": "alto"},
    "Zapopan":         {"lat": 20.68, "lon": -103.46, "altitude_m": 1560, "country": "Mexico",         "heat": "alto"},
    "Guadalajara":     {"lat": 20.68, "lon": -103.46, "altitude_m": 1560, "country": "Mexico",         "heat": "alto"},
    "Monterrey":       {"lat": 25.67, "lon": -100.24, "altitude_m": 540,  "country": "Mexico",         "heat": "extremo"},
    "Toronto":         {"lat": 43.63, "lon": -79.42,  "altitude_m": 76,   "country": "Canada",         "heat": "moderado"},
    "Vancouver":       {"lat": 49.28, "lon": -123.11, "altitude_m": 0,    "country": "Canada",         "heat": "moderado"},
    "Atlanta":         {"lat": 33.76, "lon": -84.40,  "altitude_m": 320,  "country": "United States",  "heat": "alto"},
    "Foxborough":      {"lat": 42.09, "lon": -71.26,  "altitude_m": 90,   "country": "United States",  "heat": "moderado"},
    "Arlington":       {"lat": 32.75, "lon": -97.09,  "altitude_m": 180,  "country": "United States",  "heat": "extremo"},
    "Houston":         {"lat": 29.68, "lon": -95.41,  "altitude_m": 15,   "country": "United States",  "heat": "extremo"},
    "Kansas City":     {"lat": 39.05, "lon": -94.48,  "altitude_m": 270,  "country": "United States",  "heat": "alto"},
    "Inglewood":       {"lat": 33.95, "lon": -118.34, "altitude_m": 30,   "country": "United States",  "heat": "alto"},
    "Miami Gardens":   {"lat": 25.96, "lon": -80.24,  "altitude_m": 3,    "country": "United States",  "heat": "extremo"},
    "East Rutherford": {"lat": 40.81, "lon": -74.08,  "altitude_m": 5,    "country": "United States",  "heat": "alto"},
    "Philadelphia":    {"lat": 39.90, "lon": -75.17,  "altitude_m": 12,   "country": "United States",  "heat": "alto"},
    "Santa Clara":     {"lat": 37.40, "lon": -121.97, "altitude_m": 9,    "country": "United States",  "heat": "alto"},
    "Seattle":         {"lat": 47.59, "lon": -122.33, "altitude_m": 4,    "country": "United States",  "heat": "moderado"},
}


def confederation(team: str) -> str:
    """Confederación de una selección; 'OTHER' si no está en el set de participantes."""
    return TEAM_CONFEDERATION.get(team, "OTHER")
