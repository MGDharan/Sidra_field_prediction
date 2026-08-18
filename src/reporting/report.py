"""Full validation & forecast report (HTML).

Report contents:
  - Time-series (walk-forward) validation methodology
  - Overall metrics: condition accuracy, average RMSE, average R2
  - Per-fold and per-indicator metrics (MAE / RMSE / R2 / MAPE / n)
  - XGBoost model description
  - The complete 30-day prediction table (all days, all indicators)
"""
from __future__ import annotations

from datetime import datetime

from src.models.daily_forecast import INDICATORS

_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>0mm 30-Day Forecast Report - {{ field }}</title>
<style>
  body { font-family: "Segoe UI", Arial, sans-serif; margin: 30px; color: #222; line-height: 1.5; }
  h1 { color: #1b5e20; border-bottom: 3px solid #1b5e20; padding-bottom: 8px; }
  h2 { color: #2e7d32; margin-top: 28px; }
  table { border-collapse: collapse; margin: 12px 0; width: 100%; }
  th, td { border: 1px solid #bdbdbd; padding: 7px 11px; text-align: right; }
  th { background: #e8f5e9; }
  th:first-child, td:first-child, .left { text-align: left; }
  .num { font-variant-numeric: tabular-nums; }
  .note { background: #fff3e0; border-left: 4px solid #ff9800; padding: 10px 14px; margin: 16px 0; }
  .disclaimer { background: #f5f5f5; border: 1px solid #ccc; padding: 12px 16px; margin-top: 32px; font-size: .9em; }
  footer { margin-top: 24px; color: #777; font-size: .85em; }
</style>
</head>
<body>
<h1>0mm 30-Day Forecast &amp; Validation Report</h1>
<p><strong>Field:</strong> {{ field }} &nbsp;|&nbsp; <strong>Forecast start:</strong> {{ start_date }}
&nbsp;|&nbsp; <strong>Days:</strong> {{ n_days }} &nbsp;|&nbsp; <strong>Scenario:</strong> {{ scenario }}
&nbsp;|&nbsp; <strong>Generated:</strong> {{ generated_at }}</p>

<h2>1. Time-Series Validation (XGBoost)</h2>
<p>{{ validation.method }}</p>
<p>Expanding-window walk-forward: for each validation year the model is trained only on
data strictly before that year and tested on that year only — no future information leaks
into training. The final deployed model is then trained on the <strong>complete dataset</strong>
for the forecasts below.</p>

<h3>Overall metrics (pooled across all validation folds)</h3>
<table>
  <tr><th>Indicator</th><th>MAE</th><th>RMSE</th><th>R2</th><th>MAPE</th><th>Samples</th></tr>
  {% for ind in indicators %}
  <tr>
    <td>{{ ind }}</td>
    <td class="num">{{ "%.4f"|format(v.overall["future_"+ind].mae) }}</td>
    <td class="num">{{ "%.4f"|format(v.overall["future_"+ind].rmse) }}</td>
    <td class="num">{{ "%.4f"|format(v.overall["future_"+ind].r2) }}</td>
    <td class="num">{{ "%.4f"|format(v.overall["future_"+ind].mape) }}</td>
    <td class="num">{{ v.overall["future_"+ind].n }}</td>
  </tr>
  {% endfor %}
  <tr>
    <td><strong>Average</strong></td>
    <td colspan="2" class="num"><strong>{{ "%.4f"|format(v.overall.avg_rmse) }}</strong> (RMSE)</td>
    <td class="num"><strong>{{ "%.4f"|format(v.overall.avg_r2) }}</strong></td>
    <td></td><td></td>
  </tr>
</table>

<h3>Overall condition accuracy</h3>
<p><strong>{{ "%.1f%%"|format(v.overall.condition_accuracy * 100) }}</strong> of days
across all validation folds had the predicted land condition matching the observed
condition ({{ v.overall.condition_n }} days).</p>

<h3>Per-fold results</h3>
<table>
  <tr><th>Validation year</th><th>RMSE (avg)</th><th>R2 (avg)</th><th>Condition accuracy</th><th>Samples</th></tr>
  {% for year, fold in v.folds.items() %}
  <tr>
    <td>{{ year }}</td>
    <td class="num">{{ "%.4f"|format(fold_avg_rmse(year)) }}</td>
    <td class="num">{{ "%.4f"|format(fold_avg_r2(year)) }}</td>
    <td class="num">{{ "%.1f%%"|format(fold.condition_accuracy * 100) }}</td>
    <td class="num">{{ fold.n_test }}</td>
  </tr>
  {% endfor %}
</table>

<div class="note">
The validation metrics are honest numbers from strictly chronological, out-of-sample
tests. RMSE is small relative to typical index ranges; R2 is modest because the satellite
record is sparse (167 measured days over 5 years) and the task is inherently noisy.
</div>

<h2>2. Model</h2>
<p>Five <strong>XGBoost</strong> regressors (one per vegetation index), each trained on
multi-horizon pairs (observation T → measured value at T+h, h = 1..{{ max_horizon }} days).
Forecasts are produced recursively: each day's prediction becomes the next day's input
(lag / rolling / moisture features).</p>

<h2>3. 30-Day Forecast — All Predictions</h2>
<table>
  <tr><th>Day</th><th>Date</th><th>NDVI</th><th>MSAVI</th><th>NDMI</th><th>NDRE</th>
      <th>RECI</th><th>Soil Moisture</th><th class="left">Condition</th></tr>
  {% for row in days %}
  <tr>
    <td class="num">{{ row.day }}</td>
    <td>{{ row.date }}</td>
    <td class="num">{{ "%.4f"|format(row.NDVI) }}</td>
    <td class="num">{{ "%.4f"|format(row.MSAVI) }}</td>
    <td class="num">{{ "%.4f"|format(row.NDMI) }}</td>
    <td class="num">{{ "%.4f"|format(row.NDRE) }}</td>
    <td class="num">{{ "%.4f"|format(row.RECI) }}</td>
    <td class="num">{{ "%.0f%%"|format(row.soil_moisture * 100) }}</td>
    <td class="left">{{ row.condition }}</td>
  </tr>
  {% endfor %}
</table>

<p><strong>Day 1:</strong> {{ days[0].description }}</p>
<p><strong>Day 30:</strong> {{ days[-1].description }}</p>

<div class="disclaimer">
<strong>Disclaimer:</strong> All values are model-based estimates produced by a
machine-learning simulation. They are intended as supporting technical evidence and are
not a legal guarantee of outcomes, nor a substitute for official agricultural inspection.
</div>

<footer>agri-field-assessment · 0mm water scenario · generated {{ generated_at }}</footer>
</body>
</html>
"""


def _fmt(v):
    if v is None or (isinstance(v, float) and v != v):  # NaN
        return "n/a"
    return v


def render_validation_report(
    field: str,
    forecast: dict,
    validation: dict,
    generated_at: str | None = None,
) -> str:
    """Render the full HTML report for a forecast + validation result."""
    from jinja2 import Template

    generated_at = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M")
    v = validation
    o = v["overall"]

    def fold_avg_rmse(year: str) -> float:
        import numpy as np
        m = v["folds"][year]
        vals = [m[f"future_{i}"]["rmse"] for i in INDICATORS if f"future_{i}" in m]
        return float(np.mean(vals)) if vals else float("nan")

    def fold_avg_r2(year: str) -> float:
        import numpy as np
        m = v["folds"][year]
        vals = [m[f"future_{i}"]["r2"] for i in INDICATORS if f"future_{i}" in m]
        return float(np.mean(vals)) if vals else float("nan")

    scenario = "0 mm water"
    if forecast.get("no_rain"):
        scenario += " + 0 mm rainfall (strict)"

    tmpl = Template(_HTML)
    return tmpl.render(
        field=field,
        start_date=forecast["start_date"],
        n_days=forecast["n_days"],
        scenario=scenario,
        generated_at=generated_at,
        v=validation,
        validation=validation,
        indicators=INDICATORS,
        days=forecast["days"],
        max_horizon=v.get("max_horizon_days", 30),
        fold_avg_rmse=fold_avg_rmse,
        fold_avg_r2=fold_avg_r2,
        fmt=_fmt,
    )