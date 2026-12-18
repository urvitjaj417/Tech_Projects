# AI-Based Smart Production Optimization System

End-to-end machine fault prediction and workflow optimizer. Built with **C** (sensor simulation) + **Python** (ML + dashboard) as an engineering student capstone project.

---

## What It Does

| Component | Description |
|-----------|-------------|
| Data generation | Simulated sensor readings with realistic fault injection |
| ML Model | Predicts machine failure (Logistic Regression / Random Forest / XGBoost) |
| Optimization Logic | If `failure_risk > 0.7` → reduce load / maintenance required |
| OEE Report | Overall Equipment Effectiveness per machine |
| Dashboard | Live Streamlit dashboard with charts and live predict |
| REST API | Optional Flask API for integration with factory systems |

---

## Project Structure

```
smart_production/
├── generate_data.py          ← Python data generator (no gcc needed)
├── sensor_sim.c              ← C data generator (needs gcc)
├── Makefile
├── data_loader.py            ← CSV loading and feature engineering
├── model.py                  ← Random Forest persisted for the dashboard/API
├── model_xgb.py              ← LR/RF/XGBoost comparison
├── optimizer.py              ← OEE and workflow suggestions
├── app.py                    ← Streamlit dashboard
├── flask_api.py              ← Optional Flask REST API
├── data/                     ← CSV goes here (gitignored)
├── models/                   ← .pkl models go here (gitignored)
├── requirements.txt
└── README.md
```

---

## Quick Start

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2 — Generate data

**Option A: Pure Python (recommended, no gcc needed)**
```bash
python generate_data.py
# or: python generate_data.py --records 3000 --out data/sensor_data.csv
```

**Option B: C module (faster, more realistic)**
```bash
make run
```

### Step 3 — Train the model

```bash
# Train all three models and compare
python model_xgb.py --model all

# Or just Random Forest (best results)
python model_xgb.py --model rf

# Or XGBoost (needs: pip install xgboost)
python model_xgb.py --model xgb
```

You will see printed output like:

```
[CNC_Mill_A] HIGH RISK (73%) -- Reduce load / Maintenance required
[Lathe_B]    MEDIUM RISK (51%) -- Monitor closely / Schedule inspection
[Drill_E]    LOW RISK (12%) -- Normal operation. No action needed.
```

Before using the dashboard or REST API, train and save their model with `python model.py train`.

### Step 4 — Launch the dashboard

```bash
streamlit run app.py
```

Open http://localhost:8501

### Step 5 (optional) — REST API

```bash
python flask_api.py

# Test:
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"temperature_c":130,"vibration_mms":1.5,"pressure_bar":5.0,
       "current_a":13.0,"cycle_time_s":3.5,"output_rate_uph":100}'
```

---

## Dataset Columns

| Column | Description |
|--------|-------------|
| `machine_id` | Machine identifier |
| `temperature` | Sensor temperature (°C) |
| `pressure` | Operating pressure (bar) |
| `operating_time` | Hours of continuous operation |
| `output_rate` | Units produced per hour |
| `failure` | 0 = normal, 1 = fault |
| `fault_type` | Overheating / Bearing Wear / Pressure Drop / Electrical Surge |

---

## ML Model Results

| Model | F1 Score | ROC-AUC |
|-------|----------|---------|
| Logistic Regression | ~0.65 | ~0.96 |
| Random Forest | ~0.83 | ~0.99 |
| XGBoost | ~0.85 | ~0.99 |

---

## Optimization Logic (the unique part)

```python
if failure_risk > 0.7:
    suggest = "Reduce load / Maintenance required"
elif failure_risk > 0.4:
    suggest = "Monitor closely / Schedule inspection"
else:
    suggest = "Normal operation. No action needed."
```

If a bottleneck is detected (machine risk > 1.5x fleet average):
- Increase capacity on that machine
- Suggest alternate production flow

---

## Push to GitHub

```bash
git init
git add .
git commit -m "feat: AI production optimization system (C + Python)"
git remote add origin https://github.com/YOUR_USERNAME/smart-production
git push -u origin main
```

---

## Tech Stack

- **C (gcc)** — low-level sensor data simulation
- **Python** — data engineering, ML, dashboard, API
- **scikit-learn** — Logistic Regression, Random Forest
- **XGBoost** — gradient boosting classifier
- **Streamlit + Plotly** — interactive dashboard
- **Flask** — REST API wrapper

---

*Engineering student project — demonstrating real industrial AI concepts: predictive maintenance, OEE, bottleneck detection, and workflow optimization.*
