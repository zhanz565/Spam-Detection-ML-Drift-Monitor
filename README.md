# ML Drift Monitoring & Retraining System  
**Detecting Concept Drift and Preventing Silent Model Failure**

## Overview
Machine learning models often fail **silently** in production.  
Even when code runs correctly, changes in real-world data can degrade model performance without immediate errors or alerts.

This project implements a **model health monitoring system** that:
- Detects **concept drift** without relying on immediate labels
- Tracks **performance degradation over time**
- Triggers **retraining** based on risk thresholds
- Demonstrates **performance recovery after retraining**

The system is designed to mirror how ML reliability is handled in real production environments.

---

## Why This Matters (Real Impact)
In industry, the most common cause of ML failure is **distribution shift**, not bugs or training errors.

Common failure modes:
- User behavior changes
- Language and vocabulary evolve
- Spam and fraud patterns adapt
- Data pipelines drift gradually

These failures:
- Do **not** crash systems
- Do **not** raise exceptions
- Can silently cause financial loss or degraded user experience

This project focuses on **detecting and responding to these failures early**.

---

## What This Project Does

### 1. Baseline Model
- Trains a **spam classifier** using TF-IDF + Logistic Regression
- Uses early time periods as the “training reality”
- Serves as a realistic deployed baseline

> The classification model itself is intentionally simple — the focus is on **monitoring and reliability**, not model complexity.

---

### 2. Drift Simulation
- Constructs a **time-ordered dataset** with increasing drift
- Injects realistic changes:
  - Text obfuscation (`free → fr33`, `click → cl1ck`)
  - New vocabulary (e.g. crypto / marketing trends)
  - Formatting noise and punctuation shifts

This creates controlled but realistic **concept drift over time**.

---

### 3. Performance Monitoring (With Labels)
Tracks model quality per time period using:
- **PR-AUC** (robust to class imbalance)
- **F1 score** (operational decision metric)

Produces degradation curves showing how performance worsens as drift increases.

---

### 4. Drift Detection (Without Labels)
Implements two unsupervised drift signals:

**Input Drift**
- Population Stability Index (PSI)
- Computed on stable feature summaries (mean TF-IDF per sample)

**Prediction Drift**
- Jensen–Shannon divergence on predicted probability distributions

These signals allow monitoring **before labels arrive**, which is critical in production.

---

### 5. Alerting & Retraining Logic
- Combines drift signals using configurable thresholds
- Requires consecutive violations to avoid false alarms
- Triggers retraining only when risk is sustained

This prevents unnecessary retraining while still reacting to real drift.

---

### 6. Recovery Demonstration
After retraining on recent data:
- Performance curves are recomputed
- Recovery is visualized (before vs after retrain)
- Artifacts are saved for audit and inspection

This closes the loop from **detection → decision → action**.

---

## Outputs (Artifacts)
The pipeline produces:
- CSV reports (performance and drift by period)
- Plots showing:
  - Performance degradation
  - Drift signal trends
  - Retrain trigger point
  - Performance recovery after retraining
- JSON summary of monitoring decisions

These artifacts resemble what would feed dashboards or monitoring tools.

---

## Project Structure
```
src/driftmon/
  make_time_splits.py        # Build time-ordered dataset with drift
  train_baseline.py          # Train initial deployed model
  eval_over_time.py          # Performance vs time
  drift_metrics.py           # PSI & JS divergence
  eval_drift_over_time.py    # Drift signals vs time
  monitor_and_retrain.py     # Alerting + retraining pipeline

data/
  raw/
  processed/

models/
  baseline.joblib
  retrained.joblib

reports/
  *.csv
  *.png
  monitor_summary.json
```

---

## How to Run

### Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scikit-learn matplotlib joblib rich
```

### Full Pipeline
```bash
python src/driftmon/make_time_splits.py --n_periods 6
python src/driftmon/train_baseline.py --train_periods 0,1
python src/driftmon/eval_over_time.py
python src/driftmon/eval_drift_over_time.py
```

### Monitoring + Retraining (Demo Mode)
Conservative thresholds may not trigger retraining on mild drift.
For demonstration purposes:

```bash
python src/driftmon/monitor_and_retrain.py --psi_thr 0.04 --js_thr 0.01 --min_consecutive 1
```

---

## Key Takeaways
- ML systems fail **over time**, not just at deployment
- Monitoring must work **before labels arrive**
- Drift detection should be conservative and explainable
- Retraining is a decision problem, not a reflex

---

## What This Project Demonstrates
- End-to-end ML system thinking
- Concept drift detection without labels
- Proper evaluation under class imbalance
- Risk-based alerting and retraining decisions
- Reproducible ML pipelines with saved artifacts

---

## Resume-Ready Summary
Built a production-oriented ML monitoring system that detects concept drift and performance degradation over time, triggering retraining based on unsupervised drift signals and demonstrating recovery after retrain.

