# Análisis y predicción — Mundial 2026

Modelo de predicción de resultados para el Mundial 2026 (formato 48 selecciones).
Ensemble de tres modelos sobre 49.000+ partidos internacionales históricos, con
validación continua a medida que avanza el torneo.

## Resultados actuales (pre-torneo)

**Backtest out-of-sample** (test desde 2022-06, incl. Mundial 2022, Euro/Copa 2024):

| modelo    | log-loss | Brier  | accuracy |
|-----------|----------|--------|----------|
| ENSEMBLE  | 0.869    | 0.511  | 60.0%    |
| baseline  | 1.053    | 0.635  | 47.5%    |

Calibración casi perfecta (cuando dice 75% acierta ~72%; cuando dice 90% acierta ~93%).

**Favoritos al título** (10.000 simulaciones Monte Carlo, cuadro oficial FIFA):
España 24.4% · Argentina 20.6% · Francia 10.0% · Inglaterra 7.2% · Brasil 4.1%

## Cómo funciona

### Modelos base (ensemble)
1. **Poisson / Dixon-Coles** — modela goles esperados de cada equipo → matriz completa
   de marcadores → W/E/D, marcador más probable y over/under 2.5.
2. **Elo** — regresión multinomial sobre la diferencia de rating Elo.
3. **Gradient Boosting (XGBoost)** — explota las 23 variables.

Se combinan con pesos optimizados por log-loss en validación y calibración por
temperatura. El ensemble vigente pondera ~71% XGBoost, ~28% Poisson.

### Variables (todas as-of, sin fuga de información)
- **Fuerza**: Elo dinámico (recalculado sobre toda la historia, K por torneo, ajuste
  por margen de goles y localía), prob. de victoria Elo.
- **Forma**: rendimiento reciente ponderado por recencia (vida media 1 año).
- **Ataque/Defensa**: tasas de goles a favor/en contra recientes.
- **Contexto**: localía, sede neutral, nación anfitriona, **altitud** y **calor** de la sede.
- **Ritmo**: días de descanso, carga de partidos en 30 días (fatiga).
- **Historia mutua (H2H)** y **confederación**.

### Simulador del torneo
Monte Carlo del formato 48/32: fase de grupos exacta (desempates puntos→dif. gol→goles),
8 mejores terceros, y eliminatorias con el **cuadro oficial de FIFA** (`src/bracket.py`:
emparejamientos R32 por posición de grupo, asignación de terceros respetando elegibilidad,
y árbol oficial hasta la final). Estima prob. de ganar grupo, clasificar y llegar a cada
instancia hasta el título.

### Valor de mercado (opcional)
`market_value_beta>0` ajusta el Elo vigente hacia la fuerza implícita por valor de plantel
(Transfermarkt, `data/external/market_values.csv`). Es un *prior* bayesiano transparente,
no validado en backtest (no hay valores históricos), y solo afecta a equipos con dato real.
Desactivado por defecto.

## Uso

```bash
# instalar (una vez)
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# backtest / validación del modelo
.venv/bin/python src/evaluation/backtest.py

# predicciones de los partidos por jugar
.venv/bin/python src/predict.py

# simulación del torneo (n_sims [beta_valor_mercado])
.venv/bin/python src/simulate.py 10000        # base (sin valor de mercado)
.venv/bin/python src/simulate.py 10000 0.15   # con ajuste por valor de mercado

# dashboard visual estático (reports/dashboard.html)
.venv/bin/python src/dashboard.py

# PANEL WEB INTERACTIVO (ver, registrar resultados reales y recalcular)
.venv/bin/python web/app.py        # -> http://127.0.0.1:5055

# ACTUALIZACIÓN DIARIA durante el Mundial:
# re-descarga resultados, reentrena, registra predicciones y puntúa lo ya jugado
.venv/bin/python src/update.py
```

## Panel web interactivo (`web/app.py`)

Panel en `http://127.0.0.1:5055` para usar durante el Mundial:
- Los 12 grupos con **tabla de posiciones** y los 72 partidos, cada uno con su **marcador
  predicho** (goles esperados λ + top-3 marcadores más probables) y probabilidades L/E/V.
- **Registrar el resultado real** de cada partido (se guarda en `data/manual_results.csv`).
- Botón **Recalcular**: reentrena con los resultados reales y actualiza todas las
  predicciones, posiciones y probabilidades del torneo. Los partidos jugados quedan fijos
  en la simulación y solo se simulan los pendientes.
- **Modo quiniela (perilla de riesgo)**: un slider 0–100% que genera un pronóstico por
  partido mezclando favorito + muestreo de la distribución. A 0% son todos favoritos
  (máximo acierto); subirlo arriesga batacazos para diferenciarse en una porra. El costo
  en acierto está medido en `src/evaluation/risk_experiment.py` (cada nivel de riesgo baja
  el acierto esperado a cambio de cazar más sorpresas).

## Validación continua

El dataset base (`martj42/international_results`) se actualiza a diario con los
resultados. `src/update.py` reentrena, **registra cada predicción con su snapshot
PRE-partido** (`predictions/predictions_log.csv`) y, conforme se juegan los partidos,
calcula el desempeño real acumulado (log-loss/Brier/RPS/accuracy y calibración).
Así validamos honestamente el modelo a lo largo del torneo.

## Datos
- **Fuente**: `martj42/international_results` (todos los partidos internacionales 1872–2026,
  incluye ya los fixtures del Mundial 2026). Actualización diaria.

## Pendiente / próximas iteraciones
- **Completar `market_values.csv`**: hoy tiene 27 de 48 selecciones (fuente consistente).
  Faltan 21 (sin fuente pública limpia: Transfermarkt bloquea bots). El modelo imputa por
  Elo a las faltantes. Validar el valor de mercado requeriría una serie histórica.
- **xG / xGA** — fuente candidata: dataset `eatpizzanot/soccer-dataset` (367K partidos,
  xG en ~65%, internacionales desde ~2012). Integrable como feature con imputación para
  el histórico previo a 2012.
- **Ranking FIFA histórico** — `Dato-Futbol/fifa-ranking` (1992-2024), añadible como feature.
- **Lesiones y suspensiones** de jugadores clave — dato en tiempo real, por partido.
- **Distancia de viaje** por equipo (requiere coordenadas de origen de cada selección).
- **Annex C exacto** para terceros: el simulador respeta la elegibilidad oficial de cada
  slot vía emparejamiento bipartito válido, pero no replica la tabla exacta de las 495
  combinaciones de FIFA (diferencia menor en las odds).

## Estructura
```
config/wc2026.py        Selecciones, confederaciones, anfitriones, sedes, grupos oficiales A-L
src/data/               Descarga, carga y limpieza; derivación de grupos
src/features/           Motor Elo + constructor de variables + ajuste por valor de mercado
src/models/             Modelos base + ensemble
src/evaluation/         Métricas, backtest, seguimiento de validación
src/bracket.py          Cuadro oficial de eliminatorias (R32, terceros, árbol)
src/predict.py          Predicción de fixtures
src/simulate.py         Simulador Monte Carlo del torneo
src/dashboard.py        Generador de dashboard HTML
src/update.py           Orquestador de actualización diaria
web/app.py, index.html  Panel web interactivo (Flask + frontend)
data/manual_results.csv Resultados reales ingresados (editable / desde el panel)
data/external/          market_values.csv (editable)
predictions/            Predicciones, log de snapshots y métricas
reports/                dashboard.html
```
