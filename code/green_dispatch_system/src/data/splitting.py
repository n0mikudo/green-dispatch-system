from __future__ import annotations

import math

import pandas as pd


def split_oversize_orders(
    order_df: pd.DataFrame,
    max_weight: float = 3000.0,
    max_volume: float = 15.0,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for row in order_df.to_dict(orient="records"):
        raw_order_id = int(row["raw_order_id"])
        customer_id = int(row["customer_id"])
        weight = float(row["weight"])
        volume = float(row["volume"])
        piece_count = max(math.ceil(weight / max_weight), math.ceil(volume / max_volume), 1)
        for piece_index in range(1, piece_count + 1):
            rows.append(
                {
                    "piece_id": f"O{raw_order_id}_P{piece_index:02d}",
                    "raw_order_id": raw_order_id,
                    "customer_id": customer_id,
                    "piece_index": piece_index,
                    "piece_count": piece_count,
                    "weight": weight / piece_count,
                    "volume": volume / piece_count,
                    "oversize_split": piece_count > 1,
                    "weight_imputed": bool(row["weight_imputed"]),
                    "volume_imputed": bool(row["volume_imputed"]),
                }
            )
    return pd.DataFrame(rows)

