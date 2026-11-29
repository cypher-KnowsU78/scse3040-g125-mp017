"""Stage 4: Drift monitoring (PSI), subgroup MAE, v2 retraining, and promotion."""
from copy import deepcopy
import os
from pathlib import Path
import sqlite3

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
import yaml

try:
    from .clean import clean_dataset, load_params
    from .train import FEATURES, NUMERIC, REGISTERED_MODEL_NAME, EXPERIMENT_NAME, TARGET, sha256_of
except ImportError:
    from clean import clean_dataset, load_params
    from train import FEATURES, NUMERIC, REGISTERED_MODEL_NAME, EXPERIMENT_NAME, TARGET, sha256_of


def compute_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) across quantile bins from expected."""
    exp_clean = expected.dropna().to_numpy(dtype=float)
    act_clean = actual.dropna().to_numpy(dtype=float)

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    bin_edges = np.unique(np.quantile(exp_clean, quantiles))
    if len(bin_edges) < 3:
        bin_edges = np.linspace(exp_clean.min(), exp_clean.max(), bins + 1)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_clean, bins=bin_edges)
    act_counts, _ = np.histogram(act_clean, bins=bin_edges)

    exp_pct = np.clip(exp_counts / len(exp_clean), 1e-6, None)
    act_pct = np.clip(act_counts / len(act_clean), 1e-6, None)
    psi_val = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi_val, 4)


def ensure_local_artifact_uri(db_path: str = "mlflow.db") -> None:
    """Point stored experiment artifact_location in sqlite db to local ./mlruns."""
    local_mlruns = Path("mlruns").resolve()
    local_mlruns.mkdir(parents=True, exist_ok=True)
    local_uri = local_mlruns.as_uri()
    if Path(db_path).exists():
        conn = sqlite3.connect(db_path)
        try:
            conn.execute("UPDATE experiments SET artifact_location = ?", (local_uri,))
            conn.commit()
        finally:
            conn.close()


def main() -> None:
    params = load_params()
    paths = params["paths"]
    mon_cfg = params["monitoring"]

    train_df = clean_dataset(pd.read_csv(paths["raw_train"]), params, is_train=True)
    train_df = train_df.dropna(subset=[TARGET])
    later_df = clean_dataset(pd.read_csv(paths["raw_later"]), params, is_train=False)

    # 1. PSI drift on the 6 numeric features
    psi_scores = {
        col: compute_psi(train_df[col], later_df[col], bins=mon_cfg["psi_bins"])
        for col in NUMERIC
    }
    most_drifted = max(psi_scores, key=psi_scores.get)

    # 2. v1 MAE by locality on later.csv
    v1_model = joblib.load(paths["model_output"])
    later_df = later_df.copy()
    later_df["v1_pred"] = v1_model.predict(later_df[FEATURES])

    groups = ["Sector East", "Sector West", "Market Side"]
    mae_by_group = {}
    for grp in groups:
        sub = later_df[later_df["locality"] == grp]
        mae_by_group[grp] = round(float(mean_absolute_error(sub[TARGET], sub["v1_pred"])), 2)
    worst_served = max(mae_by_group, key=mae_by_group.get)

    # 3. Date-sorted 70/30 split of later.csv and v2 retraining
    later_sorted = later_df.sort_values("date").reset_index(drop=True)
    split_idx = int(len(later_sorted) * mon_cfg["retrain_split_ratio"])
    later_retrain = later_sorted.iloc[:split_idx]
    later_check = later_sorted.iloc[split_idx:]

    retrain_df = pd.concat([train_df, later_retrain], ignore_index=True)
    v2_model = deepcopy(v1_model)
    v2_model.fit(retrain_df[FEATURES], retrain_df[TARGET])

    mae_v1_check = round(
        float(mean_absolute_error(later_check[TARGET], v1_model.predict(later_check[FEATURES]))),
        2,
    )
    mae_v2_check = round(
        float(mean_absolute_error(later_check[TARGET], v2_model.predict(later_check[FEATURES]))),
        2,
    )

    # 4. Promotion rule: promote v2 only if MAE improves by >= 10%
    threshold = mon_cfg["promotion_improvement_threshold"]
    promote_v2 = mae_v2_check <= (1.0 - threshold) * mae_v1_check
    decision = "promote" if promote_v2 else "keep"

    with open(paths["findings_report"], "r", encoding="utf-8") as f:
        findings = yaml.safe_load(f)

    if promote_v2:
        ensure_local_artifact_uri("mlflow.db")
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment(EXPERIMENT_NAME)
        with mlflow.start_run(run_name="v2_retrained") as run:
            mlflow.log_param("data_sha256", sha256_of(paths["raw_train"]))
            mlflow.log_param("retrain_rows", len(retrain_df))
            mlflow.log_metric("mae_v1_on_check", mae_v1_check)
            mlflow.log_metric("mae_v2_on_check", mae_v2_check)
            model_info = mlflow.sklearn.log_model(
                v2_model, name="model", serialization_format="cloudpickle"
            )
            v2_run_id = run.info.run_id

        client = MlflowClient()
        v2_ver = mlflow.register_model(model_info.model_uri, REGISTERED_MODEL_NAME)
        client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", v2_ver.version)

        joblib.dump(v2_model, paths["model_output"])
        findings["tracking"]["best_run_id"] = v2_run_id
        findings["tracking"]["champion_version"] = int(v2_ver.version)

        holdout = clean_dataset(pd.read_csv(paths["holdout"]), params, is_train=False)
        preds = v2_model.predict(holdout[FEATURES])
        os.makedirs("predictions", exist_ok=True)
        pd.DataFrame({"record_id": holdout["record_id"], "prediction": preds}).to_csv(
            paths["predictions_output"], index=False
        )

    findings["monitoring"] = {
        "psi": psi_scores,
        "most_drifted_feature": most_drifted,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_served,
        "mae_v1_on_check": mae_v1_check,
        "mae_v2_on_check": mae_v2_check,
        "decision": decision,
    }

    with open(paths["findings_report"], "w", encoding="utf-8") as f:
        yaml.safe_dump(findings, f, sort_keys=False)

    print("Stage 4 monitoring complete:")
    print(f"  PSI scores: {psi_scores}")
    print(f"  Most drifted feature: {most_drifted}")
    print(f"  MAE by group: {mae_by_group} (worst: {worst_served})")
    print(f"  Check MAE -> v1: {mae_v1_check} | v2: {mae_v2_check} | decision: {decision}")


if __name__ == "__main__":
    main()
