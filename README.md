# SCSE3040 MLOps Mini Project - MP017: PG Room Rent (Lucknow)

- Group ID: G125
- Problem ID: MP017 (PG Room Rent - Lucknow)
- Faculty: Dr. Ravi Pratap (Batch 8)

## Group Members
- S24CSEU0800 - Divyanshuraj
- S24CSEU0819 - DhruvGupta
- S24CSEU0793 - GADDETANISHQ
- S24CSEU1147 - SHREYANSHGUPTA
- S24CSEU0815 - DhruvGadia

## Project Structure
- `data/raw/` - DVC-tracked datasets (`train.csv.dvc`, `later.csv.dvc`) and `holdout_features.csv`
- `src/mp017/` - Modular data audit, cleaning, training, and monitoring code
- `app/main.py` - FastAPI prediction service with Pydantic validation and JSON logging
- `tests/` - Pytest unit and API tests
- `k8s/` - Kubernetes Deployment and Service manifests
- `reports/findings.yaml` - Audit, tracking, and monitoring report
- `predictions/holdout_predictions.csv` - Final champion model predictions
