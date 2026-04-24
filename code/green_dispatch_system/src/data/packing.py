from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class _Bin:
    weight: float = 0.0
    volume: float = 0.0
    piece_ids: list[str] = field(default_factory=list)


def pack_virtual_tasks(
    pieces_df: pd.DataFrame,
    customer_df: pd.DataFrame,
    max_weight: float = 3000.0,
    max_volume: float = 15.0,
    green_column: str = "is_green_strict",
    service_min: int = 20,
) -> pd.DataFrame:
    customer_lookup = customer_df.set_index("customer_id").to_dict(orient="index")
    rows: list[dict[str, object]] = []

    for customer_id, group in pieces_df.groupby("customer_id", sort=True):
        group = group.copy()
        group["load_score"] = group.apply(
            lambda row: max(float(row["weight"]) / max_weight, float(row["volume"]) / max_volume),
            axis=1,
        )
        group = group.sort_values(by=["load_score", "weight", "volume"], ascending=False)
        bins: list[_Bin] = []
        for item in group.to_dict(orient="records"):
            placed = False
            for task_bin in bins:
                if (
                    task_bin.weight + float(item["weight"]) <= max_weight + 1e-9
                    and task_bin.volume + float(item["volume"]) <= max_volume + 1e-9
                ):
                    task_bin.weight += float(item["weight"])
                    task_bin.volume += float(item["volume"])
                    task_bin.piece_ids.append(str(item["piece_id"]))
                    placed = True
                    break
            if not placed:
                bins.append(
                    _Bin(
                        weight=float(item["weight"]),
                        volume=float(item["volume"]),
                        piece_ids=[str(item["piece_id"])],
                    )
                )

        customer_info = customer_lookup[int(customer_id)]
        for bin_index, task_bin in enumerate(bins, start=1):
            rows.append(
                {
                    "task_id": f"C{int(customer_id):03d}_T{bin_index:02d}",
                    "customer_id": int(customer_id),
                    "piece_ids": "|".join(task_bin.piece_ids),
                    "weight": task_bin.weight,
                    "volume": task_bin.volume,
                    "tw_start_min": int(customer_info["tw_start_min"]),
                    "tw_end_min": int(customer_info["tw_end_min"]),
                    "service_min": service_min,
                    "is_green": bool(customer_info[green_column]),
                    "source": "base",
                }
            )

    return pd.DataFrame(rows)

