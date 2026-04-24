from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.core.models import CostBreakdown, RoutePlan, RouteStop, StaticSolution
from src.core.result_models import SolverRunSummary
from src.core.utils import ensure_dir, relative_path_str


def _solution_summary(solution: StaticSolution) -> dict:
    return {
        "solution_id": solution.solution_id,
        "problem": solution.problem,
        "total_cost": solution.total_cost,
        "total_emission": solution.total_emission,
        "used_vehicle_count": solution.used_vehicle_count,
        "route_count": len(solution.routes),
        "meta": solution.meta,
    }


def _feasibility_report(solution: StaticSolution) -> dict:
    return {
        "solution_id": solution.solution_id,
        "problem": solution.problem,
        "missing_piece_count": len(solution.meta.get("missing_piece_ids", [])),
        "duplicate_piece_count": len(solution.meta.get("duplicate_piece_ids", [])),
        "fleet_violations": solution.meta.get("fleet_violations", {}),
        "route_violation_codes": solution.meta.get("route_violation_codes", {}),
        "is_globally_feasible": (
            len(solution.meta.get("missing_piece_ids", [])) == 0
            and len(solution.meta.get("duplicate_piece_ids", [])) == 0
            and not solution.meta.get("fleet_violations", {})
            and not solution.meta.get("route_violation_codes", {})
        ),
    }


def save_solution_bundle(
    solution: StaticSolution,
    output_dir: str | Path,
    base_dir: str | Path | None = None,
) -> SolverRunSummary:
    output_path = ensure_dir(output_dir)
    best_solution_path = output_path / "best_solution.json"
    route_table_path = output_path / "route_table.csv"
    stop_table_path = output_path / "stop_table.csv"
    cost_breakdown_path = output_path / "cost_breakdown.csv"
    summary_metrics_path = output_path / "summary_metrics.json"
    run_meta_path = output_path / "run_meta.json"
    feasibility_report_path = output_path / "feasibility_report.json"

    best_solution_path.write_text(json.dumps(solution.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    route_rows = []
    stop_rows = []
    for route in solution.routes:
        route_rows.append(
            {
                "route_id": route.route_id,
                "problem": solution.problem,
                "vehicle_type_id": route.vehicle_type_id,
                "departure_min": route.departure_min,
                "return_min": route.return_min,
                "task_sequence": "|".join(route.task_sequence),
                "route_total_cost": route.cost_breakdown.total_cost,
                "route_total_emission": route.cost_breakdown.total_emission_kg,
                "policy_feasible": "POLICY_GREEN_FUEL_BEFORE_16" not in route.violation_codes,
                "violation_codes": "|".join(route.violation_codes),
            }
        )
        for stop_idx, stop in enumerate(route.stops, start=1):
            stop_rows.append(
                {
                    "route_id": route.route_id,
                    "stop_index": stop_idx,
                    "task_id": stop.task_id,
                    "customer_id": stop.customer_id,
                    "arrival_min": stop.arrival_min,
                    "service_start_min": stop.service_start_min,
                    "depart_min": stop.depart_min,
                    "wait_min": stop.wait_min,
                    "late_min": stop.late_min,
                    "load_before_weight": stop.load_before_weight,
                    "load_after_weight": stop.load_after_weight,
                    "load_before_volume": stop.load_before_volume,
                    "load_after_volume": stop.load_after_volume,
                }
            )

    route_df = pd.DataFrame(route_rows)
    stop_df = pd.DataFrame(stop_rows)
    cost_df = pd.DataFrame([route.cost_breakdown.to_dict() | {"route_id": route.route_id} for route in solution.routes])
    route_df.to_csv(route_table_path, index=False, encoding="utf-8-sig")
    stop_df.to_csv(stop_table_path, index=False, encoding="utf-8-sig")
    cost_df.to_csv(cost_breakdown_path, index=False, encoding="utf-8-sig")
    summary_metrics_path.write_text(json.dumps(_solution_summary(solution), ensure_ascii=False, indent=2), encoding="utf-8")
    feasibility_report_path.write_text(json.dumps(_feasibility_report(solution), ensure_ascii=False, indent=2), encoding="utf-8")
    run_meta_path.write_text(
        json.dumps(
            {
                "solution_id": solution.solution_id,
                "problem": solution.problem,
                "route_ids": solution.route_ids,
                "meta_keys": sorted(solution.meta.keys()),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if base_dir is None:
        base_dir = output_path

    return SolverRunSummary(
        problem=solution.problem,
        best_solution_path=relative_path_str(best_solution_path, base_dir),
        route_table_path=relative_path_str(route_table_path, base_dir),
        stop_table_path=relative_path_str(stop_table_path, base_dir),
        cost_breakdown_path=relative_path_str(cost_breakdown_path, base_dir),
        summary_metrics_path=relative_path_str(summary_metrics_path, base_dir),
        run_meta_path=relative_path_str(run_meta_path, base_dir),
        feasibility_report_path=relative_path_str(feasibility_report_path, base_dir),
    )


def load_solution_from_json(path: str | Path) -> StaticSolution:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    routes = []
    for route_payload in payload["routes"]:
        breakdown = CostBreakdown(**route_payload["cost_breakdown"])
        stops = [RouteStop(**stop_payload) for stop_payload in route_payload["stops"]]
        routes.append(
            RoutePlan(
                route_id=route_payload["route_id"],
                vehicle_type_id=route_payload["vehicle_type_id"],
                departure_min=int(route_payload["departure_min"]),
                return_min=float(route_payload["return_min"]),
                task_sequence=list(route_payload["task_sequence"]),
                stops=stops,
                cost_breakdown=breakdown,
                feasible=bool(route_payload["feasible"]),
                violation_codes=list(route_payload["violation_codes"]),
            )
        )
    return StaticSolution(
        solution_id=payload["solution_id"],
        problem=payload["problem"],
        routes=routes,
        total_cost=float(payload["total_cost"]),
        total_emission=float(payload["total_emission"]),
        used_vehicle_count={key: int(value) for key, value in payload["used_vehicle_count"].items()},
        route_ids=list(payload["route_ids"]),
        meta=dict(payload["meta"]),
    )
