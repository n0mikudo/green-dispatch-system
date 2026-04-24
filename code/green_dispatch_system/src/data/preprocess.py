from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.core.config import resolve_project_path
from src.core.result_models import PreprocessSummary
from src.core.utils import ensure_dir, relative_path_str
from .imputation import impute_order_frame
from .loaders import (
    discover_raw_workbooks,
    load_coordinate_frame,
    load_distance_frame,
    load_order_frame,
    load_time_window_frame,
)
from .packing import pack_virtual_tasks
from .splitting import split_oversize_orders
from .validators import (
    validate_coordinate_frame,
    validate_distance_frame,
    validate_order_frame,
    validate_time_window_frame,
)


def _time_to_minute(text: str) -> int:
    hour, minute = map(int, str(text).split(":"))
    return (hour - 8) * 60 + minute


def _build_customer_frame(
    coordinate_df: pd.DataFrame,
    time_window_df: pd.DataFrame,
    order_df: pd.DataFrame,
) -> pd.DataFrame:
    customers = coordinate_df.loc[coordinate_df["id"] != 0].copy()
    customers = customers.rename(columns={"id": "customer_id"})
    time_window_df = time_window_df.copy()
    time_window_df["tw_start_min"] = time_window_df["start_time"].map(_time_to_minute)
    time_window_df["tw_end_min"] = time_window_df["end_time"].map(_time_to_minute)
    merged = customers.merge(
        time_window_df[["customer_id", "tw_start_min", "tw_end_min"]],
        on="customer_id",
        how="left",
        validate="one_to_one",
    )
    merged["dist_to_center"] = (merged["x_km"] ** 2 + merged["y_km"] ** 2) ** 0.5
    merged["is_green_strict"] = merged["dist_to_center"] <= 10.0 + 1e-9
    nearest_30 = set(merged.sort_values("dist_to_center")["customer_id"].head(30).tolist())
    merged["is_green_top30"] = merged["customer_id"].isin(nearest_30)
    customers_with_orders = set(order_df["customer_id"].astype(int).tolist())
    merged["has_order"] = merged["customer_id"].isin(customers_with_orders)
    return merged[
        [
            "customer_id",
            "x_km",
            "y_km",
            "tw_start_min",
            "tw_end_min",
            "is_green_strict",
            "is_green_top30",
            "has_order",
        ]
    ].sort_values("customer_id")


def _build_node_coordinate_frame(coordinate_df: pd.DataFrame) -> pd.DataFrame:
    frame = coordinate_df.rename(columns={"id": "node_id"})
    return frame[["node_id", "type", "x_km", "y_km"]].sort_values("node_id")


def _build_distance_matrix(distance_df: pd.DataFrame) -> pd.DataFrame:
    body = distance_df.copy()
    body["node_id"] = body["node_id"].astype(int)
    columns = ["node_id"] + [int(col) for col in body.columns[1:]]
    body.columns = columns
    return body.sort_values("node_id")


def run_preprocess(config: dict) -> PreprocessSummary:
    raw_dir = resolve_project_path(config, config["data"]["raw_dir"])
    processed_dir = ensure_dir(resolve_project_path(config, config["data"]["processed_dir"]))
    project_root = Path(config["_project_root"])
    bundle = discover_raw_workbooks(raw_dir)

    coordinate_df = load_coordinate_frame(bundle.coordinate_path)
    time_window_df = load_time_window_frame(bundle.time_window_path)
    order_df = load_order_frame(bundle.order_path)
    distance_df = load_distance_frame(bundle.distance_path)

    validate_coordinate_frame(coordinate_df)
    validate_time_window_frame(time_window_df)
    validate_order_frame(order_df)
    validate_distance_frame(distance_df)

    raw_total_weight = float(order_df["weight"].fillna(0).sum())
    raw_total_volume = float(order_df["volume"].fillna(0).sum())
    missing_weight_count = int(order_df["weight"].isna().sum())
    missing_volume_count = int(order_df["volume"].isna().sum())
    oversize_raw_count = int(
        ((order_df["weight"].fillna(0) > 3000.0) | (order_df["volume"].fillna(0) > 15.0)).sum()
    )

    clean_orders = impute_order_frame(order_df)
    customer_df = _build_customer_frame(coordinate_df, time_window_df, clean_orders)
    node_coordinate_df = _build_node_coordinate_frame(coordinate_df)
    pieces_df = split_oversize_orders(
        clean_orders,
        max_weight=3000.0,
        max_volume=15.0,
    )
    tasks_df = pack_virtual_tasks(
        pieces_df,
        customer_df,
        max_weight=3000.0,
        max_volume=15.0,
        green_column="is_green_strict",
        service_min=int(config["time"]["service_min"]),
    )
    distance_matrix_df = _build_distance_matrix(distance_df)

    customers_path = processed_dir / "customers_master.csv"
    orders_path = processed_dir / "orders_clean.csv"
    pieces_path = processed_dir / "shipment_pieces.csv"
    tasks_path = processed_dir / "virtual_tasks.csv"
    distance_path = processed_dir / "distance_matrix.csv"
    node_coord_path = processed_dir / "node_coordinates.csv"
    audit_path = processed_dir / "audit_report.json"

    customer_df.to_csv(customers_path, index=False, encoding="utf-8-sig")
    clean_orders.to_csv(orders_path, index=False, encoding="utf-8-sig")
    pieces_df.to_csv(pieces_path, index=False, encoding="utf-8-sig")
    tasks_df.to_csv(tasks_path, index=False, encoding="utf-8-sig")
    distance_matrix_df.to_csv(distance_path, index=False, encoding="utf-8-sig")
    node_coordinate_df.to_csv(node_coord_path, index=False, encoding="utf-8-sig")

    depot_row = node_coordinate_df.loc[node_coordinate_df["node_id"] == 0].iloc[0]

    audit_report = {
        "raw_coordinate_file": relative_path_str(bundle.coordinate_path, project_root),
        "raw_time_window_file": relative_path_str(bundle.time_window_path, project_root),
        "raw_order_file": relative_path_str(bundle.order_path, project_root),
        "raw_distance_file": relative_path_str(bundle.distance_path, project_root),
        "raw_total_weight": raw_total_weight,
        "raw_total_volume": raw_total_volume,
        "clean_total_weight": float(clean_orders["weight"].sum()),
        "clean_total_volume": float(clean_orders["volume"].sum()),
        "missing_weight_count": missing_weight_count,
        "missing_volume_count": missing_volume_count,
        "oversize_raw_order_count": oversize_raw_count,
        "piece_count": int(len(pieces_df)),
        "virtual_task_count": int(len(tasks_df)),
        "customer_count": int(len(customer_df)),
        "customers_with_orders": int(customer_df["has_order"].sum()),
        "green_customer_count_strict": int(customer_df["is_green_strict"].sum()),
        "green_customer_count_top30": int(customer_df["is_green_top30"].sum()),
        "green_customers_strict": customer_df.loc[customer_df["is_green_strict"], "customer_id"].astype(int).tolist(),
        "nearest_30_customers": customer_df.loc[customer_df["is_green_top30"], "customer_id"].astype(int).tolist(),
        "processed_files": {
            "customers_master": relative_path_str(customers_path, project_root),
            "orders_clean": relative_path_str(orders_path, project_root),
            "shipment_pieces": relative_path_str(pieces_path, project_root),
            "virtual_tasks": relative_path_str(tasks_path, project_root),
            "distance_matrix": relative_path_str(distance_path, project_root),
            "node_coordinates": relative_path_str(node_coord_path, project_root),
        },
        "depot": {
            "node_id": 0,
            "x_km": float(depot_row["x_km"]),
            "y_km": float(depot_row["y_km"]),
        },
    }
    audit_path.write_text(json.dumps(audit_report, ensure_ascii=False, indent=2), encoding="utf-8")

    return PreprocessSummary(
        metrics=audit_report,
        files={
            "customers_master": relative_path_str(customers_path, project_root),
            "orders_clean": relative_path_str(orders_path, project_root),
            "shipment_pieces": relative_path_str(pieces_path, project_root),
            "virtual_tasks": relative_path_str(tasks_path, project_root),
            "distance_matrix": relative_path_str(distance_path, project_root),
            "node_coordinates": relative_path_str(node_coord_path, project_root),
            "audit_report": relative_path_str(audit_path, project_root),
        },
    )
