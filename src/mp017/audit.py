import yaml
import pandas as pd


def load_params(params_path: str = "params.yaml") -> dict:
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def audit_train_data(train_path: str, holdout_path: str, later_path: str) -> dict:
    train = pd.read_csv(train_path)
    holdout = pd.read_csv(holdout_path)
    later = pd.read_csv(later_path)

    # 1. Leaking column (present in train, missing in holdout, ~1.0 corr with target)
    extra_cols = sorted(list(set(train.columns) - set(holdout.columns) - {"rent_rs"}))
    leaking_col = extra_cols[0] if extra_cols else None

    # 2. Unit mixup (Market Side building_age_yr recorded in months -> factor 12)
    group_means = train.groupby("locality")["building_age_yr"].mean()
    mixup_group = group_means.idxmax()
    mixup_present = bool(group_means.max() > 5 * group_means.min())

    # 3. Sentinel value (-1 in meals_per_day)
    sentinel_count = int((train["meals_per_day"] == -1).sum())

    # 4. Duplicate rows
    dup_count = int(train.duplicated().sum())

    # 5. Stuck sensor check
    train_sorted = train.sort_values("date")
    num_cols = [
        "distance_to_campus_km",
        "room_area_sqft",
        "sharing",
        "meals_per_day",
        "building_age_yr",
        "wifi_mbps",
    ]
    stuck_found = False
    for col in num_cols:
        s = train_sorted[col]
        runs = (s != s.shift()).cumsum()
        max_run = train_sorted.groupby(runs).size().max()
        if max_run >= 15:
            stuck_found = True

    # 6. Target typos (10x spikes)
    median_rent = train["rent_rs"].median()
    typo_count = int((train["rent_rs"] > 5 * median_rent).sum())

    # 7. Spelling variants
    spelling_issue = (
        set(train["furnishing"].unique()) != set(later["furnishing"].unique())
        or set(train["locality"].unique()) != set(later["locality"].unique())
    )

    return {
        "leaking_column": {"present": leaking_col is not None, "column": leaking_col},
        "unit_mixup": {
            "present": mixup_present,
            "column": "building_age_yr" if mixup_present else None,
            "group_value": str(mixup_group) if mixup_present else None,
            "factor": 12 if mixup_present else None,
        },
        "sentinel_value": {
            "present": sentinel_count > 0,
            "column": "meals_per_day" if sentinel_count > 0 else None,
            "value": -1 if sentinel_count > 0 else None,
            "count": sentinel_count if sentinel_count > 0 else None,
        },
        "duplicate_rows": {
            "present": dup_count > 0,
            "count": dup_count if dup_count > 0 else None,
        },
        "stuck_sensor": {
            "present": stuck_found,
            "column": None,
            "start_date": None,
            "end_date": None,
        },
        "target_typos": {
            "present": typo_count > 0,
            "count": typo_count if typo_count > 0 else None,
        },
        "spelling_variants": {
            "present": bool(spelling_issue),
            "column": None,
            "true_levels": None,
        },
    }


if __name__ == "__main__":
    params = load_params()
    results = audit_train_data(
        params["paths"]["raw_train"],
        params["paths"]["holdout"],
        params["paths"]["raw_later"],
    )
    print("Audit results for MP017 (Group G125):")
    for issue, details in results.items():
        print(f"  {issue}: {details}")
