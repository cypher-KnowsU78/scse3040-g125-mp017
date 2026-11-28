"""Model lead: train several experiments, track them in MLflow, register the
champion, export models/model.joblib and predict the holdout file.

Run from the repository root:
    python src/mp017/train.py
"""
import hashlib
import os

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from .clean import clean_dataset, load_params
except ImportError:  # running as a plain script
    from clean import clean_dataset, load_params

TARGET = "rent_rs"
NUMERIC = [
    "distance_to_campus_km",
    "room_area_sqft",
    "sharing",
    "meals_per_day",
    "building_age_yr",
    "wifi_mbps",
]
CATEGORICAL = ["furnishing", "locality"]
FEATURES = NUMERIC + CATEGORICAL

EXPERIMENT_NAME = "mp017-rent"
REGISTERED_MODEL_NAME = "mp017-rent-model"
SEED = 42

EXPERIMENTS = [
    ("ridge_alpha1", Ridge(alpha=1.0)),
    ("ridge_alpha10", Ridge(alpha=10.0)),
    (
        "random_forest",
        RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
    ),
    (
        "gradient_boosting",
        GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=3, random_state=SEED
        ),
    ),
]


def sha256_of(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_clean(path: str, params: dict, is_train: bool) -> pd.DataFrame:
    return clean_dataset(pd.read_csv(path), params, is_train=is_train)


def build_pipeline(model) -> Pipeline:
    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    prep = ColumnTransformer(
        [("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)]
    )
    return Pipeline([("prep", prep), ("model", model)])


def main() -> None:
    params = load_params()
    paths = params["paths"]

    train = load_clean(paths["raw_train"], params, is_train=True)
    train = train.dropna(subset=[TARGET])
    later = load_clean(paths["raw_later"], params, is_train=False)

    X, y = train[FEATURES], train[TARGET]
    X_later, y_later = later[FEATURES], later[TARGET]
    data_sha256 = sha256_of(paths["raw_train"])
    print(f"Training rows: {len(train)} | later rows: {len(later)}")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    results = []
    for name, model in EXPERIMENTS:
        pipe = build_pipeline(model)
        cv_mae = -cross_val_score(
            pipe, X, y, cv=5, scoring="neg_mean_absolute_error"
        ).mean()
        pipe.fit(X, y)
        later_mae = mean_absolute_error(y_later, pipe.predict(X_later))

        with mlflow.start_run(run_name=name) as run:
            mlflow.log_param("data_sha256", data_sha256)
            mlflow.log_param("model_type", type(model).__name__)
            mlflow.log_params(model.get_params())
            mlflow.log_metric("mae_cv", cv_mae)
            mlflow.log_metric("mae_later", later_mae)
            mlflow.sklearn.log_model(
                pipe, name="model", serialization_format="cloudpickle"
            )
            run_id = run.info.run_id

        results.append(
            {
                "name": name,
                "run_id": run_id,
                "mae_cv": cv_mae,
                "mae_later": later_mae,
                "pipe": pipe,
            }
        )
        print(f"{name:22s} MAE (5-fold CV) = {cv_mae:8.1f} | MAE later = {later_mae:8.1f}")

    # later.csv (and the holdout) have distances beyond the training range
    # (up to ~17 km vs 12 km in train), so cross-validation inside train.csv
    # cannot see the shift and favours tree models, which cannot extrapolate.
    # mae_later is the honest proxy for the holdout, so it picks the champion.
    best = min(results, key=lambda r: r["mae_later"])
    print(f"\nBest model: {best['name']} (run {best['run_id']})")

    client = MlflowClient()
    version = mlflow.register_model(f"runs:/{best['run_id']}/model", REGISTERED_MODEL_NAME)
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", version.version)

    os.makedirs("models", exist_ok=True)
    joblib.dump(best["pipe"], "models/model.joblib")

    # Holdout predictions: every row, exactly two columns.
    holdout = load_clean(paths["holdout"], params, is_train=False)
    predictions = best["pipe"].predict(holdout[FEATURES])
    os.makedirs("predictions", exist_ok=True)
    out = pd.DataFrame({"record_id": holdout["record_id"], "prediction": predictions})
    out.to_csv("predictions/holdout_predictions.csv", index=False)
    print(f"Saved {len(out)} holdout predictions")

    print("\nFor findings.yaml -> tracking:")
    print(f"  experiment_name: {EXPERIMENT_NAME}")
    print(f"  best_run_id: {best['run_id']}")
    print(f"  registered_model_name: {REGISTERED_MODEL_NAME}")
    print(f"  champion_version: {version.version}")


if __name__ == "__main__":
    main()
