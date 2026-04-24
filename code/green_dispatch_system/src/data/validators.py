from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from src.core.exceptions import DataValidationError


def validate_coordinate_frame(df: pd.DataFrame) -> None:
    if len(df) != 99:
        raise DataValidationError(f"Coordinate workbook row count mismatch: {len(df)}")
    required = {"type", "id", "x_km", "y_km"}
    if set(df.columns) != required:
        raise DataValidationError(f"Coordinate columns mismatch: {df.columns.tolist()}")
    if df["id"].nunique() != 99:
        raise DataValidationError("Coordinate IDs are not unique.")
    depot = df.loc[df["id"] == 0]
    if depot.empty:
        raise DataValidationError("Depot id=0 not found in coordinate data.")


def validate_time_window_frame(df: pd.DataFrame) -> None:
    if len(df) != 98:
        raise DataValidationError(f"Time window record count mismatch: {len(df)}")
    required = {"customer_id", "start_time", "end_time"}
    if set(df.columns) != required:
        raise DataValidationError(f"Time window columns mismatch: {df.columns.tolist()}")
    if df["customer_id"].nunique() != 98:
        raise DataValidationError("Time window customer IDs are not unique.")


def validate_order_frame(df: pd.DataFrame) -> None:
    if len(df) != 2169:
        raise DataValidationError(f"Order record count mismatch: {len(df)}")
    required = {"raw_order_id", "weight", "volume", "customer_id"}
    if set(df.columns) != required:
        raise DataValidationError(f"Order columns mismatch: {df.columns.tolist()}")
    if df["raw_order_id"].nunique() != 2169:
        raise DataValidationError("Order IDs are not unique.")


def validate_distance_frame(df: pd.DataFrame) -> None:
    if len(df) != 99:
        raise DataValidationError(f"Distance matrix row count mismatch: {len(df)}")
    if len(df.columns) != 100:
        raise DataValidationError(f"Distance matrix column count mismatch: {len(df.columns)}")
    node_ids = df["node_id"].astype(int).tolist()
    if sorted(node_ids) != list(range(99)):
        raise DataValidationError("Distance matrix node ids are not 0..98.")
    numeric = df.drop(columns=["node_id"]).astype(float)
    matrix = numeric.to_numpy()
    for idx in range(matrix.shape[0]):
        if not math.isclose(matrix[idx, idx], 0.0, abs_tol=1e-9):
            raise DataValidationError(f"Distance matrix diagonal at {idx} is not zero.")
    if not (abs(matrix - matrix.T) <= 1e-6).all():
        raise DataValidationError("Distance matrix is not symmetric.")


def validate_processed_tables(
    customers_path: Path,
    orders_path: Path,
    pieces_path: Path,
    tasks_path: Path,
) -> None:
    for path in (customers_path, orders_path, pieces_path, tasks_path):
        if not path.exists():
            raise DataValidationError(f"Processed file missing: {path}")
