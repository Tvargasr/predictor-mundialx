# predictor-mundial

Predictor de partidos para la **fase de grupos del Mundial de Fútbol 2026** usando ratings ELO, regresión logística y modelos de Poisson para predicción de goles.

## Descripción

El sistema entrena con 154 años de resultados internacionales (1872–2026, ~49k partidos) y produce predicciones de marcador y resultado para los 72 partidos de la fase de grupos del Mundial 2026 (48 equipos, 12 grupos).

## Fuentes de Datos

| Archivo | Descripción |
|---|---|
| `data/raw/results.csv` | 49,412 partidos internacionales 1872–2026 (Kaggle) |
| `data/raw/former_names.csv` | Mapeo de nombres históricos de selecciones |
| `data/raw/goalscorers.csv` | Registros de goles individuales |
| `data/raw/shootouts.csv` | Resultados de tandas de penaltis |

## Metodología

### 1. Sistema ELO

- **K-factor por competición**: Mundial FIFA (60) > Clasificación WC (40) > Torneos continentales (35) > Clasificatorios (25) > Amistosos (15)
- **Ventaja de local**: +100 ELO en partidos no neutrales (USA, México, Canadá como locales)
- **Multiplicador de margen**: `1 + ln(1 + |goles_diff|)`, máximo 2.5
- Rating inicial: 1500 para todos en 1872; convergencia natural tras 154 años de datos

### 2. Feature Engineering (17 variables)

| Feature | Descripción |
|---|---|
| `elo_home / elo_away / elo_diff` | Ratings ELO antes del partido |
| `is_neutral` | Venue neutral (0/1) |
| `home/away_recent_win_rate` | Tasa de victorias, últimos 10 partidos |
| `home/away_recent_goals_scored/conceded` | Promedio de goles, últimos 10 |
| `home/away_form_goal_diff` | Diferencia de goles promedio, últimos 10 |
| `h2h_home/draw/away_win_rate` | Historial cara a cara |
| `h2h_home/away_avg_goals` | Promedio de goles H2H |

La forma reciente usa decaimiento exponencial (λ=0.85) y los amistosos tienen peso 0.5.

### 3. Modelos

- **Regresión Logística** (outcome): predicción 3-clases (local/empate/visitante), calibrada con isotonic regression, `class_weight='balanced'`
- **GLM Poisson** (goles): dos modelos separados para goles locales y visitantes
- **Ensemble**: 60% logística + 40% probabilidades derivadas de Poisson

### 4. Estrategia de Entrenamiento

- **Training**: partidos 2000-2021 (~21k filas)
- **Validación**: partidos 2022-2025 (~4.5k filas, incluye Mundial 2022)
- **Split temporal** (no aleatorio): evita data leakage en el ELO secuencial
- **Reentrenamiento final**: datos completos antes de predecir

## Instalación

```bash
pip install -r requirements.txt
```

## Uso

```bash
# Generar predicciones del Mundial 2026 (output/group_stage_predictions.csv)
python main.py

# Ruta de salida personalizada
python main.py --output mis_predicciones.csv

# Backtest walk-forward en WC 2010, 2014, 2018, 2022
python main.py --backtest

# Semilla para reproducibilidad
python main.py --seed 42

# Sin output de progreso
python main.py --quiet
```

## Formato del CSV de Salida

```
group, match_number, date, home_team, away_team,
home_goals_pred, away_goals_pred,
home_win_prob, draw_prob, away_win_prob,
predicted_result   ← H (local) / D (empate) / A (visitante)
```

## Resultados del Backtest

*(Generado con `python main.py --backtest`)*

| Año WC | Partidos | Accuracy | Log-loss | MAE Goles L | MAE Goles V |
|--------|----------|----------|----------|-------------|-------------|
| 2010   | 48       | 0.479    | 1.088    | 1.047       | 0.688       |
| 2014   | 48       | 0.562    | 0.964    | 0.830       | 1.002       |
| 2018   | 48       | 0.562    | 1.021    | 0.920       | 0.726       |
| 2022   | 48       | 0.604    | 1.048    | 1.042       | 0.932       |
| **Media** | **48** | **0.552** | **1.030** | **0.960** | **0.837** |

> Baseline aleatoria log-loss: 1.099 (ln 3). Un modelo útil debe estar por debajo.

## Estructura del Proyecto

```
predictor-mundial/
├── .claude/
│   └── settings.json          # Configuración de Claude Code
├── data/
│   └── raw/                   # CSVs originales de Kaggle
├── src/
│   ├── fixtures.py            # Grupos y fixtures del WC 2026
│   ├── elo.py                 # Sistema ELO + EloIndex (O(log n) lookup)
│   ├── features.py            # Feature engineering (TeamMatchIndex, H2HIndex)
│   ├── model.py               # Regresión logística, Poisson, evaluación, backtest
│   └── predict.py             # Pipeline de predicción end-to-end
├── output/
│   └── group_stage_predictions.csv
├── requirements.txt
└── main.py                    # CLI
```

## Limitaciones

- No incluye datos de lesiones, suspensiones ni convocatorias actuales
- No usa ranking FIFA en tiempo real (ELO lo aproxima dinámicamente)
- Datos de Kaggle pueden no incluir los últimos partidos de junio 2026
- Goles predichos son la moda de la distribución Poisson (no simulación Monte Carlo)

## Dónde Actualizar los Datos

Para incorporar partidos más recientes antes del torneo:
- [football-data.co.uk](https://www.football-data.co.uk/)
- [RSSSF](https://www.rsssf.org/)
- Dataset original de Kaggle: buscar "international football results"
