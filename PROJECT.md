# AI-Based Agricultural Field Condition & 30-Day Water Impact Assessment System

## 1. Project Overview

Build an AI/ML-based agricultural decision-support and evidence-generation system that analyzes historical and current field data to estimate:

1. The **current condition of an agricultural field**.
2. The predicted field condition **30 days into the future if no additional water is supplied**.
3. The predicted field condition **30 days into the future if a specified amount of water is supplied**.

The system is intended to provide **data-driven supporting evidence** for farmers and agricultural authorities when assessing field water requirements.

The system must not claim that the prediction is absolute proof or guarantee. Every prediction must include model performance metrics and, where possible, uncertainty/confidence information.

---

# 2. Problem Statement

Farmers may experience insufficient water availability for agricultural fields and may need to demonstrate the current and expected future impact of water scarcity.

Traditional assessment may depend heavily on manual field inspection and subjective observations.

This project develops a data-driven system using satellite-derived vegetation indices, water information, historical observations, and environmental variables to:

- assess current field condition;
- forecast field condition 30 days ahead under a no-additional-water scenario;
- simulate the expected condition 30 days ahead under a specified irrigation scenario;
- compare the two scenarios quantitatively;
- generate an evidence-oriented field assessment report.

---

# 3. Primary Input Data

## Required

- NDVI
- MSAVI
- NDMI
- NDRE
- RECI
- Water/Irrigation data
- Date
- Field/Farm identifier, if available

## Recommended additional variables

If available:

- Soil moisture
- Rainfall
- Temperature
- Humidity
- Evapotranspiration
- Soil type
- Crop type
- Crop growth stage
- Latitude
- Longitude
- Irrigation date
- Irrigation quantity
- Historical weather
- Field area

Do not invent unavailable variables.

---

# 4. Data Period

The dataset contains historical observations approximately from **2021 to present**.

Preserve the temporal nature of the data.

Do NOT randomly shuffle the complete dataset before splitting.

Use time-based training, validation, and testing.

Example:

- Training: 2021–2024
- Validation: 2025
- Test: 2026

The exact split must be configurable according to the actual dataset.

---

# 5. Missing-Value Handling

The dataset contains missing/null values.

Do NOT simply delete all rows containing nulls.

Perform:

1. Missing-value analysis.
2. Missing percentage calculation for every column.
3. Identification of consecutive missing periods.
4. Identification of possible satellite/cloud-related missing observations.
5. Identification of whether missing water values mean unknown, zero irrigation, or unavailable measurement.

Never automatically convert unknown water values to zero.

## Interpolation

For suitable short time gaps:

- Use time-aware interpolation.
- Prefer field-specific interpolation where sufficient observations exist.
- Preserve original values.
- Create flags indicating imputed values.

Example:

```text
NDVI_original
NDVI_imputed
NDVI_missing_flag
```

Large gaps must not be blindly interpolated.

The preprocessing pipeline must generate a data-quality report.

---

# 6. Data Cleaning

Implement:

- Date parsing
- Duplicate detection
- Duplicate removal
- Column-name normalization
- Numeric type conversion
- Missing-value analysis
- Outlier detection
- Invalid-value detection
- Time ordering
- Field-wise sorting
- Unit validation where possible

Never silently remove data.

All preprocessing decisions must be logged.

---

# 7. Feature Engineering

Create useful temporal and agricultural features.

## Temporal features

- Year
- Month
- Day of year
- Week
- Season
- Days since previous observation
- Days since previous irrigation

## Lag features

Where sufficient historical data exists:

- NDVI lag 1
- NDVI lag 2
- MSAVI lag 1
- MSAVI lag 2
- NDMI lag 1
- NDMI lag 2
- NDRE lag 1
- RECI lag 1

Create configurable lag windows.

## Rolling features

Where appropriate:

- 7-day rolling mean
- 14-day rolling mean
- 30-day rolling mean
- rolling standard deviation
- vegetation trend
- moisture trend

Rolling windows must respect field boundaries and chronological order.

---

# 8. Prediction Tasks

## Task A — Current Field Condition

Predict the current field condition from available measurements.

Potential classes:

- Healthy
- Normal
- Mild Stress
- Moderate Stress
- Severe Stress

Final class thresholds must NOT be arbitrarily invented.

Prefer:

1. Agriculture/domain literature-supported thresholds.
2. Expert-defined thresholds.
3. Data-driven clustering followed by domain validation.

Store threshold definitions in a configuration file.

---

## Task B — 30-Day No-Water Forecast

Estimate the expected field condition approximately 30 days after the observation date under a no-additional-irrigation scenario.

Possible outputs:

- Future NDVI
- Future MSAVI
- Future NDMI
- Future NDRE
- Future RECI
- Future field-condition class

Do not assume that "no irrigation" means "no water". Natural rainfall must be treated separately when rainfall data is available.

---

## Task C — 30-Day Water Scenario

The user can provide a proposed irrigation amount.

Example:

```text
Proposed water = 20 mm
Forecast horizon = 30 days
```

The system estimates the expected future condition under the specified irrigation scenario.

Possible outputs:

- Predicted NDVI after 30 days
- Predicted MSAVI after 30 days
- Predicted NDMI after 30 days
- Predicted NDRE after 30 days
- Predicted RECI after 30 days
- Predicted condition
- Difference from no-water scenario

---

# 9. Scenario Comparison

The most important visualization is:

```text
                    FIELD
                      |
          +-----------+-----------+
          |                       |
      NO WATER                WATER SUPPLIED
          |                       |
          v                       v
    30-DAY FORECAST         30-DAY FORECAST
          |                       |
          +-----------+-----------+
                      |
                      v
              SCENARIO COMPARISON
```

Display:

| Indicator | Current | No Water | With Water | Difference |
|---|---:|---:|---:|---:|
| NDVI | ... | ... | ... | ... |
| MSAVI | ... | ... | ... | ... |
| NDMI | ... | ... | ... | ... |
| NDRE | ... | ... | ... | ... |
| RECI | ... | ... | ... | ... |
| Condition | ... | ... | ... | ... |

---

# 10. Recommended ML Architecture

Compare multiple models.

## Baseline models

- Linear Regression
- Logistic Regression
- Random Forest
- XGBoost
- LightGBM, if available

## Time-series models

Evaluate suitable models such as:

- XGBoost with lag/rolling features
- Random Forest with temporal features
- LSTM
- GRU

Do NOT automatically select deep learning because it is more complex.

Select the final model based on validation performance, robustness, interpretability, and data size.

---

# 11. Multi-Output Forecasting

For the 30-day forecast, support multi-output regression.

```text
Input
NDVI
MSAVI
NDMI
NDRE
RECI
Water
Weather
Temporal features
Lag features
Rolling features
        |
        v
Prediction Model
        |
        +---- Future NDVI
        +---- Future MSAVI
        +---- Future NDMI
        +---- Future NDRE
        +---- Future RECI
```

The architecture may use independent regressors, multi-output regression, or a multi-task neural network.

Compare approaches experimentally.

---

# 12. Evaluation

## Classification

For current-condition classification:

- Accuracy
- Precision
- Recall
- F1-score
- Macro F1
- Confusion Matrix
- ROC-AUC where appropriate

## Regression

For future indicator prediction:

- MAE
- RMSE
- R²
- MAPE only where mathematically appropriate

Do not report fabricated accuracy.

All metrics must be calculated from the actual held-out test set.

---

# 13. Time-Series Validation

Avoid data leakage.

Never use future observations to construct historical features.

For example, a 2023 prediction must not use information from 2024, 2025, or 2026.

Use chronological splits and, where practical, walk-forward validation.

---

# 14. Uncertainty

The system should provide uncertainty where possible.

For example:

```text
Predicted NDMI = 0.24
Prediction interval = 0.19–0.29
```

or:

```text
Severe Stress
Confidence: 87%
```

Do not confuse model confidence with guaranteed correctness.

---

# 15. Explainability

Implement model explainability.

Preferred:

- SHAP
- Feature importance
- Partial dependence where appropriate

The report should explain major factors affecting the prediction.

---

# 16. Evidence Report

Generate a professional field assessment report.

The report should contain:

## Field Information

- Field ID
- Observation date
- Crop
- Field area
- Location, if available

## Current Condition

- Current NDVI
- Current MSAVI
- Current NDMI
- Current NDRE
- Current RECI
- Current water information
- Current condition

## Scenario A — No Additional Water

- Predicted 30-day indices
- Predicted condition
- Expected change

## Scenario B — Water Supplied

- Proposed water amount
- Predicted 30-day indices
- Predicted condition
- Expected improvement/change

## Comparison

Provide a table and graph comparing:

```text
Current
vs
30-Day No Water
vs
30-Day With Water
```

## Model Performance

Display actual test metrics.

## Data Sources

Include dataset/source information.

## Disclaimer

The report must clearly state that predictions are model-based estimates and should be considered supporting technical evidence rather than a legal guarantee or substitute for official agricultural inspection.

---

# 17. Dashboard

Build a web dashboard.

## Backend

Python + FastAPI

## ML

Python:

- pandas
- numpy
- scikit-learn
- XGBoost
- optionally LightGBM
- optionally PyTorch/TensorFlow

## Frontend

React + TypeScript.

Streamlit may be used for a rapid prototype, but React + FastAPI is preferred for the final version.

## Visualization

Use Plotly, Recharts, or equivalent.

---

# 18. Dashboard Pages

## Page 1 — Overview

Show:

- Total fields
- Current stressed fields
- Historical observations
- Data quality
- Model performance

## Page 2 — Field Analysis

User selects:

```text
Field
Date
```

Display:

- Current condition
- Current indices
- Historical trend

## Page 3 — 30-Day Forecast

Show:

- No-water scenario
- Water scenario
- Proposed irrigation amount

## Page 4 — Scenario Comparison

Interactive chart:

```text
Current
No Water
With Water
```

## Page 5 — Evidence Report

Allow report generation.

---

# 19. Project Structure

```text
agri-field-assessment/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── sample/
│
├── configs/
│   └── config.yaml
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_missing_value_analysis.ipynb
│   ├── 03_feature_engineering.ipynb
│   └── 04_model_comparison.ipynb
│
├── src/
│   ├── data/
│   │   ├── loader.py
│   │   ├── cleaning.py
│   │   └── preprocessing.py
│   │
│   ├── features/
│   │   └── engineering.py
│   │
│   ├── models/
│   │   ├── current_condition.py
│   │   ├── forecast.py
│   │   └── scenario.py
│   │
│   ├── evaluation/
│   │   └── metrics.py
│   │
│   ├── explainability/
│   │   └── shap_analysis.py
│   │
│   └── reporting/
│       └── report_generator.py
│
├── backend/
│   └── main.py
│
├── frontend/
│
├── models/
├── reports/
├── tests/
├── requirements.txt
├── README.md
├── PROJECT.md
└── SKILL.md
```

---

# 20. Development Rules

1. Never fabricate dataset values.
2. Never fabricate model accuracy.
3. Never silently delete rows containing missing values.
4. Never randomly split chronological data.
5. Prevent data leakage.
6. Keep raw data unchanged.
7. Save processed data separately.
8. Make preprocessing reproducible.
9. Save trained models with version information.
10. Log experiments.
11. Make model parameters configurable.
12. Include unit tests.
13. Handle invalid user input.
14. Validate uploaded datasets.
15. Make the system work with the user's real dataset once provided.

---

# 21. First Development Phase

Before implementing the complete ML system:

1. Inspect the actual dataset.
2. Identify all columns.
3. Identify field IDs.
4. Identify date range.
5. Calculate missing-value percentages.
6. Identify duplicate rows.
7. Identify observation frequency.
8. Analyze distributions.
9. Identify water-data meaning.
10. Determine whether enough data exists for 30-day forecasting.
11. Generate a data-quality report.
12. Only after this should model development begin.

The coding agent must NOT assume the dataset schema before inspecting the actual data.

---

# 22. Expected Final Output

For a selected field:

```text
FIELD: F001
DATE: 2026-08-18

CURRENT CONDITION
------------------
NDVI: ...
MSAVI: ...
NDMI: ...
NDRE: ...
RECI: ...

Condition: Moderate Water Stress


30-DAY WITHOUT ADDITIONAL WATER
--------------------------------
NDVI: ...
MSAVI: ...
NDMI: ...
NDRE: ...
RECI: ...

Predicted Condition: Severe Stress


30-DAY WITH WATER
-----------------
Water Applied: XX mm

NDVI: ...
MSAVI: ...
NDMI: ...
NDRE: ...
RECI: ...

Predicted Condition: Improved


SCENARIO DIFFERENCE
-------------------
NDVI improvement: ...
NDMI improvement: ...
Overall condition change: ...


MODEL PERFORMANCE
-----------------
Classification F1: ...
Forecast MAE: ...
Forecast RMSE: ...
Forecast R²: ...


UNCERTAINTY
-----------
...
```
