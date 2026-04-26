from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import load_workbook

from src.core.exceptions import DataValidationError
from src.core.models import Customer, EvalContext, ShipmentPiece, Task, VehicleType
from src.core.enums import EnergyType, TailSpeedMode
from src.eval.speed_profile import build_speed_calendar
from .runtime_refinement import refine_tasks_for_fleet


@dataclass(slots=True)
class RawWorkbookBundle:
    coordinate_path: Path
    time_window_path: Path
    order_path: Path
    distance_path: Path


def _workbook_signature(path: Path) -> tuple[int, int, list[tuple[Any, ...]]]:
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(min_row=1, max_row=min(3, ws.max_row), values_only=True))
    wb.close()
    return ws.max_row, ws.max_column, rows


def discover_raw_workbooks(raw_dir: Path) -> RawWorkbookBundle:
    if not raw_dir.exists():
        raise DataValidationError(f"Raw data directory not found: {raw_dir}")
    xlsx_files = sorted(raw_dir.glob("*.xlsx"))
    if len(xlsx_files) < 4:
        raise DataValidationError(f"Expected at least 4 xlsx files in {raw_dir}, found {len(xlsx_files)}")

    signatures: dict[Path, tuple[int, int, list[tuple[Any, ...]]]] = {
        path: _workbook_signature(path) for path in xlsx_files
    }

    coordinate_path = next(
        (
            path
            for path, (rows, cols, sample) in signatures.items()
            if rows == 100 and cols == 4 and len(sample) >= 2 and sample[1][1] == 0
        ),
        None,
    )
    time_window_path = next(
        (path for path, (rows, cols, _sample) in signatures.items() if rows == 99 and cols == 3),
        None,
    )
    order_path = next(
        (path for path, (rows, cols, _sample) in signatures.items() if rows == 2170 and cols == 4),
        None,
    )
    distance_path = next(
        (path for path, (rows, cols, _sample) in signatures.items() if rows == 100 and cols == 100),
        None,
    )

    if not all([coordinate_path, time_window_path, order_path, distance_path]):
        raise DataValidationError("Failed to identify all raw workbooks from signatures.")

    return RawWorkbookBundle(
        coordinate_path=coordinate_path,
        time_window_path=time_window_path,
        order_path=order_path,
        distance_path=distance_path,
    )


def load_coordinate_frame(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    df.columns = ["type", "id", "x_km", "y_km"]
    return df


def load_time_window_frame(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    df.columns = ["customer_id", "start_time", "end_time"]
    return df


def load_order_frame(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    df.columns = ["raw_order_id", "weight", "volume", "customer_id"]
    return df


def load_distance_frame(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, header=None)
    header = df.iloc[0].tolist()
    body = df.iloc[1:].copy()
    body.columns = header
    body = body.rename(columns={body.columns[0]: "node_id"})
    return body


def load_processed_frame(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def build_default_vehicle_types(fixed_cost: float) -> dict[str, VehicleType]:
    return {
        "F3000": VehicleType("F3000", EnergyType.FUEL, 3000.0, 13.5, 60, fixed_cost),
        "F1500": VehicleType("F1500", EnergyType.FUEL, 1500.0, 10.8, 50, fixed_cost),
        "F1250": VehicleType("F1250", EnergyType.FUEL, 1250.0, 6.5, 50, fixed_cost),
        "E3000": VehicleType("E3000", EnergyType.ELECTRIC, 3000.0, 15.0, 10, fixed_cost),
        "E1250": VehicleType("E1250", EnergyType.ELECTRIC, 1250.0, 8.5, 15, fixed_cost),
    }


def load_eval_context(processed_dir: Path, config: dict[str, Any]) -> EvalContext:
    customers_df = load_processed_frame(processed_dir / "customers_master.csv")
    orders_df = load_processed_frame(processed_dir / "orders_clean.csv")
    pieces_df = load_processed_frame(processed_dir / "shipment_pieces.csv")
    tasks_df = load_processed_frame(processed_dir / "virtual_tasks.csv")
    distance_df = load_processed_frame(processed_dir / "distance_matrix.csv")
    node_coords_df = load_processed_frame(processed_dir / "node_coordinates.csv")

    customers = {
        int(row["customer_id"]): Customer(
            customer_id=int(row["customer_id"]),
            x=float(row["x_km"]),
            y=float(row["y_km"]),
            tw_start_min=int(row["tw_start_min"]),
            tw_end_min=int(row["tw_end_min"]),
            is_green_strict=bool(row["is_green_strict"]),
            is_green_top30=bool(row["is_green_top30"]),
            has_order=bool(row["has_order"]),
        )
        for row in customers_df.to_dict(orient="records")
    }

    pieces = {
        str(row["piece_id"]): ShipmentPiece(
            piece_id=str(row["piece_id"]),
            raw_order_id=int(row["raw_order_id"]),
            customer_id=int(row["customer_id"]),
            piece_index=int(row["piece_index"]),
            piece_count=int(row["piece_count"]),
            weight=float(row["weight"]),
            volume=float(row["volume"]),
            oversize_split=bool(row["oversize_split"]),
        )
        for row in pieces_df.to_dict(orient="records")
    }

    tasks = {
        str(row["task_id"]): Task(
            task_id=str(row["task_id"]),
            customer_id=int(row["customer_id"]),
            piece_ids=tuple(piece_id for piece_id in str(row["piece_ids"]).split("|") if piece_id),
            weight=float(row["weight"]),
            volume=float(row["volume"]),
            tw_start_min=int(row["tw_start_min"]),
            tw_end_min=int(row["tw_end_min"]),
            service_min=int(row["service_min"]),
            is_green=bool(row["is_green"]),
            source=str(row.get("source", "base")),
        )
        for row in tasks_df.to_dict(orient="records")
    }

    distance_matrix: dict[int, dict[int, float]] = {}
    for row in distance_df.to_dict(orient="records"):
        node_id = int(row["node_id"])
        distance_matrix[node_id] = {
            int(key): float(value)
            for key, value in row.items()
            if key != "node_id"
        }

    node_coords = {
        int(row["node_id"]): (float(row["x_km"]), float(row["y_km"]))
        for row in node_coords_df.to_dict(orient="records")
    }
    ratios: list[float] = []
    node_ids = sorted(node_coords)
    for idx, i in enumerate(node_ids):
        xi, yi = node_coords[i]
        for j in node_ids[idx + 1 :]:
            xj, yj = node_coords[j]
            euclidean = ((xi - xj) ** 2 + (yi - yj) ** 2) ** 0.5
            road = distance_matrix[i][j]
            if euclidean > 1e-9 and road > 0:
                ratios.append(road / euclidean)
    road_distance_ratio = sum(ratios) / len(ratios) if ratios else 1.0

    tail_mode = TailSpeedMode(config["time"]["speed_tail_mode"])
    speed_calendar = build_speed_calendar(tail_mode)
    vehicles = build_default_vehicle_types(float(config["cost"]["fixed_cost_per_vehicle"]))

    cost_params = {
        "wait_cost_per_hour": float(config["cost"]["wait_cost_per_hour"]),
        "late_cost_per_hour": float(config["cost"]["late_cost_per_hour"]),
        "fuel_price_per_liter": float(config["cost"]["fuel_price_per_liter"]),
        "elec_price_per_kwh": float(config["cost"]["elec_price_per_kwh"]),
        "carbon_price_per_kg": float(config["cost"]["carbon_price_per_kg"]),
        "fuel_emission_kg_per_liter": float(config["cost"]["fuel_emission_kg_per_liter"]),
        "elec_emission_kg_per_kwh": float(config["cost"]["elec_emission_kg_per_kwh"]),
    }

    top30_green_customers = {
        int(customer_id)
        for customer_id, customer in customers.items()
        if customer.is_green_top30
    }

    if bool(config.get("data", {}).get("runtime_refinement_enabled", True)):
        tasks, pieces = refine_tasks_for_fleet(tasks, pieces, max_weight=1500.0, max_volume=10.8)

    return EvalContext(
        customers=customers,
        tasks=tasks,
        pieces=pieces,
        vehicles=vehicles,
        distance_matrix=distance_matrix,
        speed_calendar=speed_calendar,
        cost_params=cost_params,
        top30_green_customers=top30_green_customers,
        node_coords=node_coords,
        road_distance_ratio=road_distance_ratio,
    )
