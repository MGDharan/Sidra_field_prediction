# 0mm 30-Day Land Forecast

A simple "what-if" tool: **if no water is added to your land, what happens to
it over the next 30 days?**

For every day (Day 1 → Day 30) it predicts the vegetation values **NDVI, MSAVI,
NDMI, NDRE, RECI** and tells you the **condition of the land on that day in
plain language** (e.g. "Your land is in good condition - the vegetation is
growing normally.").

The scenario is always **0 mm of additional water** (no irrigation). Natural
rainfall is still simulated from the historical day-of-year average.

## Quick Start

```bash
pip install -r requirements.txt
```

### 1. Prepare data

Place the raw Excel files (one per vegetation index, plus daily weather) in
`data/raw/`.

### 2. Build features

```bash
python -m src.run_pipeline --config configs/config.yaml
```

Produces `data/processed/featured.csv`.

### 3. Train the model

```bash
python -m src.train --config configs/config.yaml
```

Trains one XGBoost regressor per indicator on multi-horizon pairs
(observation T → measured value at T+h). Held-out test performance on the
current BETEL data (2026, trained on 2021–2024):

| Target | MAE | RMSE | R² |
|---|---|---|---|
| NDVI | 0.078 | 0.097 | 0.50 |
| MSAVI | 0.077 | 0.095 | 0.35 |
| NDMI | 0.074 | 0.088 | 0.51 |
| NDRE | 0.054 | 0.067 | 0.60 |
| RECI | 1.815 | 2.371 | 0.06 |
| **Average** | — | **0.544** | — |

### 4. Run the API

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Interactive docs at `http://localhost:8000/docs`.

### 5. Call the forecast

```bash
curl -X POST http://localhost:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{"field": "Field 1"}'
```

Optional `"date": "2026-08-17"` to start from a specific day.

Use `"no_rain": true` for the strictest scenario: **0 mm irrigation AND zero
rainfall for the entire 30 days** — the land dries out via evapotranspiration.

```bash
curl -X POST http://localhost:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{"field": "Field 1", "no_rain": true}'
```

Each day also includes `soil_moisture` (0..1, fraction of plant-available soil
water remaining).

### Example response

```json
{
  "field": "Field 1",
  "start_date": "2026-08-17",
  "n_days": 30,
  "water_mm": 0.0,
  "water_unit": "mm",
  "days": [
    {
      "day": 1,
      "date": "2026-08-18",
      "NDVI": 0.7412,
      "MSAVI": 0.4643,
      "NDMI": 0.3131,
      "NDRE": 0.5194,
      "RECI": 7.0473,
      "condition": "Normal",
      "description": "Your land is in good condition - the vegetation is growing normally."
    }
  ]
}
```

Other endpoints: `GET /health`, `GET /fields`.

## Tests

```bash
python -m pytest tests -q
```

## Configuration

Everything lives in `configs/config.yaml`:

- forecast horizon (30 days)
- interpolation gap limits
- train / test dates
- XGBoost hyperparameters
- condition-class thresholds and plain-language descriptions

## Methodology & Limitations

- **Recursive simulation**: each day's prediction becomes the next day's input
  (lag / rolling / moisture features), so the curve evolves day by day.
- **Weather**: future weather uses day-of-year climatology from the dataset,
  not a weather forecast.
- **0 mm means no irrigation**; by default natural rain is still simulated from
  climatology. With `no_rain: true` the strictest case is simulated.
- **Water-balance stress adjustment**: the trained model reacts only weakly to
  rainfall (no long droughts exist in the historical record), so a simple
  moisture bucket is layered on top. Every day the soil loses
  `ET_DAILY_MM` (5 mm) through evapotranspiration; when the bucket empties,
  the indices are scaled down. These values (see `src/models/daily_forecast.py`)
  are documented assumptions, not learned parameters.
- The dataset has no irrigation records, so the model learns vegetation
  response from historical precipitation. Outputs are **model-based estimates,
  not guarantees**, and do not substitute for official agricultural inspection.
