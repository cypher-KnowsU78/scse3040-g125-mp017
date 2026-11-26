import numpy as np
import pandas as pd
import yaml


def load_params(params_path: str = "params.yaml") -> dict:
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def clean_dataset(df: pd.DataFrame, params: dict, is_train: bool = True) -> pd.DataFrame:
    cleaned = df.copy()
    data_cfg = params["data"]

    if is_train:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    leaking_col = data_cfg["leaking_col"]
    if leaking_col in cleaned.columns:
        cleaned = cleaned.drop(columns=[leaking_col])

    mixup_col = data_cfg["unit_mixup_col"]
    mixup_grp = data_cfg["unit_mixup_group"]
    mixup_fac = data_cfg["unit_mixup_factor"]
    if is_train and mixup_col in cleaned.columns:
        mask = cleaned[data_cfg["group_col"]] == mixup_grp
        cleaned.loc[mask, mixup_col] = cleaned.loc[mask, mixup_col] / mixup_fac

    sentinel_col = data_cfg["sentinel_col"]
    sentinel_val = data_cfg["sentinel_val"]
    if sentinel_col in cleaned.columns:
        cleaned[sentinel_col] = cleaned[sentinel_col].replace(sentinel_val, np.nan)

    return cleaned


if __name__ == "__main__":
    params = load_params()
    raw_train = pd.read_csv(params["paths"]["raw_train"])
    cleaned_train = clean_dataset(raw_train, params, is_train=True)
    print(f"Raw shape: {raw_train.shape} -> Cleaned shape: {cleaned_train.shape}")
