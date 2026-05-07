# Predictive Maintenance System — Centrifugal Pump
An end-to-end predictive maintenance system designed to reduce unplanned equipment downtime in oil & gas operations.

The system monitors pump sensor data in real time, predicts failure risk, and triggers actionable alerts before breakdown occurs.

## Real-world impact

In oil & gas operations, a single unplanned pump failure can cost $50,000–$500,000.

This system is designed to:
- Detect failure conditions early
- Reduce downtime
- Enable condition-based maintenance

Built as a full system — not just a model.

**Dataset:** AI4I 2020 (UCI)  https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset


**Status:** Phase 6 complete · Digital Twin in progress

---

## Demo

> [streamlit-dashboard-2026-05-07-18-01-47.webm](https://github.com/user-attachments/assets/2d04c6dc-fded-41bc-abc8-d0ef4bbdcaea)
> Shows:

Health drops
Probability spikes
CRITICAL alert appears

<img width="1920" height="921" alt="Screenshot (165)" src="https://github.com/user-attachments/assets/2cb76ed0-fe09-4e2e-bfc1-6f8841aecb5b" />

- Real-time health score
- Failure probability tracking
- Alert system (HEALTHY / WARNING / CRITICAL)
- Live sensor simulation

---

## Why this matters

Unplanned equipment failures in industrial systems are expensive.

This system moves from **time-based maintenance → condition-based maintenance** by continuously monitoring sensor data and predicting failure risk early enough to act.

---

## Key features

- Real-time predictions via FastAPI
- Live monitoring dashboard (Streamlit)
- Sensor simulator with failure injection
- Feature engineering from raw signals
- Class imbalance handling (SMOTE)
- Recall-optimized ML model
- Prediction logging (SQLite)
- Drift detection (KS test)
- Automated retraining pipeline
- Hot model reload (no downtime)
- Weekly health reports

---

## Architecture

Sensors (simulated)
│
▼
FastAPI API
├── Feature Engineering
├── Scaling
├── ML Model
├── Logger (SQLite)
▼
Streamlit Dashboard

Background Jobs
├── Drift Detection
├── Auto-Retraining
└── Reporting


---

## Model summary

<details>

### Problem
Binary classification — failure vs no failure

### Challenge
Severe class imbalance (~3% failures)

### Approach
- Feature engineering
- SMOTE balancing
- Random Forest model
- Threshold tuning for recall

### Results

| Metric | Value |
|------|------|
| Recall | 87.4% |
| Precision | 79.2% |
| F1-score | 83.1% |
| AUC | 0.974 |
| Threshold | 0.30 |

</details>

---

## Project structure
predictive_maintenance/
├── api.py
├── simulator.py
├── dashboard.py
├── logger.py
├── drift_detector.py
├── retrain.py
├── scheduler.py
├── health_report.py
├── models/
└── notebooks/
--
Requirements
```
fastapi
uvicorn
streamlit
scikit-learn
imbalanced-learn
pandas
numpy
matplotlib
seaborn
scipy
schedule
joblib
fpdf2
requests
```
Install all with:
```bash
pip install -r requirements.txt
```

---

## Quickstart

```bash
git clone https://github.com/yourusername/predictive-maintenance.git
cd predictive-maintenance
pip install -r requirements.txt

uvicorn api:app --reload
python simulator.py
streamlit run dashboard.py

API

POST /predict

Returns:

failure probability
health score
risk level

GET /health
Check API status

GET /docs
Interactive API docs

Roadmap
 ML model
 API + dashboard
 Drift detection
 Auto-retraining
 Digital Twin (SolidWorks + Three.js)
 RUL prediction (LSTM)
 Cloud deployment

Author
Chibuikem Onodingene
Mechanical Engineer · Machine Learning Engineer
linkedIn-- www.linkedin.com/in/chibuikem-onodingene-9a34172b9
Nigeria


## What I’m looking for

I’m interested in opportunities in:
- Machine Learning Engineering
- Predictive Maintenance / Reliability Engineering
- Industrial AI applications

Open to internships, graduate roles, and collaborations.
