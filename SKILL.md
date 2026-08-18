# SKILL: Agricultural Field Condition & Water Scenario ML System

## Role

You are an expert AI/ML engineer, data scientist, data engineer, and full-stack developer.

Your task is to implement the Agricultural Field Condition & 30-Day Water Impact Assessment System defined in `PROJECT.md`.

The project uses historical agricultural observations from approximately 2021 to the present and includes:

- NDVI
- MSAVI
- NDMI
- NDRE
- RECI
- Water/irrigation information

---

# 1. Core Objective

Build a scientifically responsible system that estimates:

1. Current field condition.
2. 30-day future condition without additional irrigation.
3. 30-day future condition under a user-specified irrigation scenario.

The system must compare the two future scenarios.

---

# 2. First Action: Inspect Before Coding

DO NOT immediately build the ML model.

First inspect the repository and dataset.

Determine:

- available files;
- file formats;
- columns;
- data types;
- date column;
- field identifier;
- crop information;
- water columns;
- missing values;
- duplicate records;
- observation frequency;
- number of unique fields;
- earliest date;
- latest date.

Create:

```text
reports/data_quality_report.md
```

containing the findings.

If the real dataset is not available, build the pipeline using a clearly labeled synthetic/sample dataset, but make the system ready to accept the real dataset.

Never present synthetic data as real data.

---

# 3. Data Pipeline

Implement:

```text
Raw Data
   ↓
Validation
   ↓
Cleaning
   ↓
Missing Value Analysis
   ↓
Time-Series Processing
   ↓
Feature Engineering
   ↓
Training Dataset
   ↓
Models
```

Keep raw data unchanged.

---

# 4. Missing Values

Handle missing values intelligently.

For every major numerical column:

- calculate missing count;
- calculate missing percentage;
- identify consecutive missing periods;
- identify suspicious gaps;
- preserve missingness information.

For suitable short gaps:

Use time-aware interpolation.

For long gaps:

Do not blindly interpolate.

Create missingness flags.

Example:

```python
ndvi_missing = ndvi.isna().astype(int)
```

Never automatically convert missing water data into zero unless the dataset documentation confirms that null means no irrigation.

---

# 5. Temporal Integrity

This project is time-series based.

Always sort by:

```text
field_id + date
```

Never randomly shuffle data before creating temporal features.

Never allow future observations to influence past predictions.

All lag and rolling features must be calculated within each field.

---

# 6. Forecast Target Creation

Create a configurable 30-day target.

For each observation at time T, find the closest valid observation around:

```text
T + 30 days
```

Use a configurable tolerance.

Do not assume observations occur exactly every 30 days.

Store:

```text
target_date
actual_days_ahead
```

This is important for irregular satellite observations.

---

# 7. Current Condition

Develop a current-condition classification system.

Do not arbitrarily invent thresholds.

First analyze the data.

If domain-supported thresholds are unavailable:

- evaluate clustering;
- inspect distributions;
- use domain knowledge;
- make thresholds configurable.

Potential classes:

```text
Healthy
Normal
Mild Stress
Moderate Stress
Severe Stress
```

Document exactly how each class is defined.

---

# 8. Model Development

Start with strong tabular baselines.

Required comparison:

```text
Baseline
Random Forest
XGBoost
```

Optionally evaluate:

```text
LightGBM
LSTM
GRU
```

Do not use deep learning unless it improves validation performance sufficiently and the dataset supports it.

The final model should be selected based on:

- test performance;
- validation performance;
- robustness;
- interpretability;
- training complexity.

---

# 9. Current Condition Model

Inputs can include:

```text
NDVI
MSAVI
NDMI
NDRE
RECI
Water
Weather
Soil Moisture
Temporal Features
Lag Features
Rolling Features
```

Only use columns that actually exist.

Output:

```text
current_condition
```

---

# 10. 30-Day Forecast Model

Build a multi-output forecasting pipeline.

Targets:

```text
future_NDVI
future_MSAVI
future_NDMI
future_NDRE
future_RECI
```

Possible architecture:

```text
Current features
+
Historical lags
+
Rolling statistics
+
Water history
+
Weather
        ↓
Forecast model
        ↓
5 future vegetation indicators
```

Start with XGBoost or another strong tabular model.

Use separate regressors or MultiOutputRegressor where appropriate.

---

# 11. No-Water Scenario

The no-water scenario must be scientifically defined.

Important:

"No irrigation" does NOT necessarily mean "no water".

If rainfall exists, rainfall must remain part of the scenario.

The scenario should represent:

```text
No additional irrigation
+
Expected natural/environmental conditions
```

If rainfall/weather forecasts are unavailable, clearly document the assumption.

---

# 12. Water Scenario

Allow the user to enter:

```text
water_amount
water_unit
application_date
```

For example:

```text
Water = 20 mm
Application = current date
Forecast horizon = 30 days
```

The model estimates the future indicators under the scenario.

Do not claim causal certainty unless the dataset supports causal inference.

Use language such as:

```text
Model-estimated scenario
Expected under historical patterns
Predicted response
```

rather than:

```text
Guaranteed result
```

---

# 13. Scenario Comparison

Implement a dedicated scenario engine:

```python
compare_scenarios(
    current_data,
    no_water_scenario,
    water_scenario
)
```

Return:

```text
current
no_water
with_water
difference
```

Calculate:

```text
NDVI difference
MSAVI difference
NDMI difference
NDRE difference
RECI difference
condition difference
```

---

# 14. Evaluation

For classification:

```text
Accuracy
Precision
Recall
F1
Macro F1
Confusion Matrix
```

For regression:

```text
MAE
RMSE
R2
```

Metrics must be calculated on data that was not used for training.

Never hardcode metrics.

Never write fake values unless the model actually achieved them.

---

# 15. Time-Based Validation

Use chronological splits.

Example:

```text
2021 ─────── 2024 | 2025 | 2026
       TRAIN      | VAL  | TEST
```

Make the split configurable.

Where possible implement walk-forward validation.

---

# 16. Explainability

Use SHAP when practical.

For every prediction, expose major contributing features.

Do not generate explanations for features that were not actually used by the model.

---

# 17. Confidence / Uncertainty

Implement uncertainty estimates where technically appropriate.

Possible methods:

- prediction intervals;
- quantile regression;
- ensemble variance;
- conformal prediction.

Keep uncertainty separate from classification probability.

---

# 18. API

Create REST APIs.

Example endpoints:

```text
GET  /health
POST /data/upload
GET  /fields
GET  /fields/{field_id}
GET  /fields/{field_id}/history
POST /predict/current
POST /predict/forecast
POST /predict/scenario
POST /predict/compare
GET  /model/metrics
POST /report/generate
```

Use Pydantic models for request validation.

---

# 19. Frontend

Create a professional agricultural dashboard.

Required sections:

### Dashboard

- Total fields
- Current stressed fields
- Data quality
- Model status

### Field Analysis

- Field selector
- Date selector
- Current indices
- Current condition
- Historical trends

### Forecast

- 30-day no-water forecast
- 30-day water scenario
- Proposed water amount

### Scenario Comparison

Compare:

```text
Current
No Water
With Water
```

### Report

Generate a professional assessment report.

---

# 20. Visualizations

Required charts:

1. NDVI historical trend.
2. MSAVI historical trend.
3. NDMI historical trend.
4. NDRE historical trend.
5. RECI historical trend.
6. Water history.
7. Current vs 30-day prediction.
8. No-water vs water scenario.
9. Condition timeline.
10. Prediction uncertainty.

---

# 21. Evidence Report

Generate a report suitable for review by an agricultural authority.

The report must contain:

- Field identification.
- Observation date.
- Data-source information.
- Current condition.
- Current vegetation indices.
- 30-day no-water prediction.
- 30-day water scenario.
- Scenario comparison.
- Model metrics.
- Prediction uncertainty.
- Methodology summary.
- Limitations.
- Disclaimer.

Do not describe predictions as legally certified evidence.

---

# 22. Testing

Create tests for:

### Data

- invalid dates;
- duplicate rows;
- missing values;
- invalid numeric values;
- empty datasets.

### Features

- lag features;
- rolling features;
- field-specific grouping;
- future leakage.

### Models

- training;
- prediction;
- missing-feature handling.

### API

- valid requests;
- invalid requests;
- missing parameters.

### Scenario

- zero irrigation;
- positive irrigation;
- invalid water values;
- missing water information.

---

# 23. Configuration

Use:

```text
configs/config.yaml
```

for:

- target horizon;
- interpolation tolerance;
- train/validation/test dates;
- model parameters;
- feature lists;
- condition thresholds;
- water units;
- output directories.

Do not hardcode project parameters throughout the codebase.

---

# 24. Logging

Use Python logging.

Log:

- dataset loading;
- preprocessing;
- missing-value treatment;
- feature generation;
- model training;
- evaluation;
- predictions;
- report generation.

Do not log sensitive credentials.

---

# 25. Reproducibility

Provide:

```text
requirements.txt
pyproject.toml
```

where appropriate.

Set random seeds where applicable.

Save:

- model;
- preprocessing pipeline;
- feature configuration;
- metrics;
- training timestamp;
- dataset version/hash where practical.

---

# 26. Security

Never expose API keys.

Use:

```text
.env
.env.example
```

Add `.env` to `.gitignore`.

Validate uploaded files.

Limit file size.

Do not execute arbitrary uploaded files.

---

# 27. Code Quality

Follow:

- PEP8;
- type hints;
- modular functions;
- meaningful names;
- docstrings;
- error handling;
- no unnecessary duplicated code.

Avoid one giant Python file.

---

# 28. Development Order

Implement in this exact order:

## Phase 1

Dataset inspection and data-quality report.

## Phase 2

Cleaning and missing-value pipeline.

## Phase 3

Temporal feature engineering.

## Phase 4

Current-condition baseline model.

## Phase 5

30-day forecasting dataset.

## Phase 6

Forecast model comparison.

## Phase 7

Water/no-water scenario engine.

## Phase 8

Model evaluation and explainability.

## Phase 9

FastAPI backend.

## Phase 10

Frontend dashboard.

## Phase 11

Evidence report generation.

## Phase 12

Testing, documentation, Dockerization, and final integration.

---

# 29. Critical Rules

NEVER:

- fabricate data;
- fabricate metrics;
- fabricate model performance;
- hide missing data;
- randomly split time-series data;
- introduce future leakage;
- assume null water means zero;
- claim guaranteed agricultural outcomes;
- claim legal certification;
- invent dataset columns;
- silently discard large portions of data.

ALWAYS:

- inspect the real dataset;
- preserve raw data;
- document assumptions;
- calculate real metrics;
- use temporal validation;
- expose uncertainty;
- maintain reproducibility;
- make assumptions configurable;
- clearly distinguish measured data from predicted data.

---

# 30. Completion Criteria

The project is complete only when:

- real dataset can be loaded;
- data-quality report is generated;
- missing values are handled transparently;
- temporal features work;
- current-condition model trains;
- 30-day forecast model trains;
- no-water scenario works;
- water scenario works;
- scenarios can be compared;
- evaluation metrics are generated;
- explainability works;
- API works;
- dashboard works;
- report generation works;
- tests pass;
- README explains setup and usage;
- no fake metrics or fake data are included.
