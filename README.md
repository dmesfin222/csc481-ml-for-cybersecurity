# CSC-481: Machine Learning for Cybersecurity — Predictive Modeling & Data Quality Automation

**Summary:** Trains a classifier to detect risky events in synthetic auth data and runs data-quality checks before modeling.

## What this shows
- Data validation (schema/nulls/duplicates)
- Feature engineering from auth logs (fail counts, ip/user frequency)
- Supervised ML (Logistic Regression) with metrics

## Run
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python build_dataset.py
python train.py
```
Outputs: `dataset.csv`, `metrics.json`
