from __future__ import annotations

import statistics

import pandas as pd


def _safe_median(values: list[float], fallback: float) -> float:
    return statistics.median(values) if values else fallback


def impute_order_frame(order_df: pd.DataFrame) -> pd.DataFrame:
    df = order_df.copy()
    valid = df[(df["weight"].notna()) & (df["volume"].notna()) & (df["weight"] > 0) & (df["volume"] > 0)].copy()
    valid["weight_per_volume"] = valid["weight"] / valid["volume"]
    valid["volume_per_weight"] = valid["volume"] / valid["weight"]

    global_weight_per_volume = statistics.median(valid["weight_per_volume"].tolist())
    global_volume_per_weight = statistics.median(valid["volume_per_weight"].tolist())

    customer_weight_per_volume = (
        valid.groupby("customer_id")["weight_per_volume"].apply(list).to_dict()
    )
    customer_volume_per_weight = (
        valid.groupby("customer_id")["volume_per_weight"].apply(list).to_dict()
    )

    df["weight_imputed"] = False
    df["volume_imputed"] = False
    df["imputation_rule"] = "none"

    for idx, row in df.iterrows():
        customer_id = int(row["customer_id"])
        weight = row["weight"]
        volume = row["volume"]

        if pd.isna(weight) and not pd.isna(volume):
            ratio = _safe_median(
                customer_weight_per_volume.get(customer_id, []),
                global_weight_per_volume,
            )
            df.at[idx, "weight"] = float(volume) * ratio
            df.at[idx, "weight_imputed"] = True
            df.at[idx, "imputation_rule"] = "weight_from_customer_or_global_weight_per_volume"
        elif pd.isna(volume) and not pd.isna(weight):
            ratio = _safe_median(
                customer_volume_per_weight.get(customer_id, []),
                global_volume_per_weight,
            )
            df.at[idx, "volume"] = float(weight) * ratio
            df.at[idx, "volume_imputed"] = True
            df.at[idx, "imputation_rule"] = "volume_from_customer_or_global_volume_per_weight"

    return df

