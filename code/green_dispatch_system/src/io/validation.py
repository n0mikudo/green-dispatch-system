from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.core.config import resolve_project_path
from src.core.utils import ensure_dir
from src.io.export_tables import load_solution_from_json


KEY_PROCESSED_FILES = [
    "audit_report.json",
    "customers_master.csv",
    "orders_clean.csv",
    "shipment_pieces.csv",
    "virtual_tasks.csv",
    "distance_matrix.csv",
    "node_coordinates.csv",
]
KEY_OUTPUT_FILES = [
    "best_solution.json",
    "route_table.csv",
    "stop_table.csv",
    "cost_breakdown.csv",
    "summary_metrics.json",
    "run_meta.json",
    "feasibility_report.json",
]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: Any = None) -> None:
    checks.append({"name": name, "passed": bool(passed), "detail": detail})


def _contains_absolute_or_private_path(path: Path, project_root: Path) -> bool:
    if not path.exists() or path.suffix.lower() not in {".json", ".csv", ".toml", ".md", ".txt"}:
        return False
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except TypeError:
        text = path.read_text(encoding="utf-8")
    project_root_text = str(project_root)
    patterns = [
        re.escape(project_root_text),
        r"[A-Za-z]:\\",
        r"[A-Za-z]:/",
        r"/Users/",
        r"\\Users\\",
        r"Desktop\\",
        r"Desktop/",
        r"桌面",
    ]
    return any(re.search(pattern, text) for pattern in patterns)


def _validate_problem_outputs(problem_dir: Path, problem: str, checks: list[dict[str, Any]]) -> None:
    for file_name in KEY_OUTPUT_FILES:
        path = problem_dir / file_name
        _add_check(checks, f"{problem}.{file_name}.exists_nonempty", path.exists() and path.stat().st_size > 0)
    if not (problem_dir / "best_solution.json").exists():
        return

    solution = load_solution_from_json(problem_dir / "best_solution.json")
    feasibility = _read_json(problem_dir / "feasibility_report.json")
    _add_check(checks, f"{problem}.globally_feasible", feasibility.get("is_globally_feasible") is True, feasibility)

    assignment_map = solution.meta.get("assignment_map", {})
    route_ids = {route.route_id for route in solution.routes}
    _add_check(
        checks,
        f"{problem}.assignment_map_covers_routes",
        route_ids.issubset(set(assignment_map)),
        {"missing": sorted(route_ids - set(assignment_map))[:20]},
    )
    mismatch = [
        route.route_id
        for route in solution.routes
        if assignment_map.get(route.route_id, route.vehicle_type_id) != route.vehicle_type_id
    ]
    _add_check(checks, f"{problem}.assignment_map_matches_vehicle_type", not mismatch, {"mismatch": mismatch[:20]})

    cost_path = problem_dir / "cost_breakdown.csv"
    summary_path = problem_dir / "summary_metrics.json"
    if cost_path.exists() and summary_path.exists():
        cost_df = pd.read_csv(cost_path)
        summary = _read_json(summary_path)
        cost_sum = float(cost_df["total_cost"].sum()) if "total_cost" in cost_df else 0.0
        _add_check(
            checks,
            f"{problem}.cost_breakdown_sums_to_summary",
            abs(cost_sum - float(summary.get("total_cost", 0.0))) <= 1e-6,
            {"cost_sum": cost_sum, "summary_total_cost": summary.get("total_cost")},
        )


def validate_results(config: dict[str, Any], write_report: bool = True) -> dict[str, Any]:
    project_root = Path(config["_project_root"]).resolve()
    processed_dir = resolve_project_path(config, config["data"]["processed_dir"])
    output_root = resolve_project_path(config, config["project"]["output_dir"])
    checks: list[dict[str, Any]] = []

    for file_name in KEY_PROCESSED_FILES:
        path = processed_dir / file_name
        _add_check(checks, f"processed.{file_name}.exists_nonempty", path.exists() and path.stat().st_size > 0)

    audit_path = processed_dir / "audit_report.json"
    if audit_path.exists():
        audit = _read_json(audit_path)
        _add_check(checks, "processed.green_count_strict_is_15", audit.get("green_customer_count_strict") == 15, audit.get("green_customer_count_strict"))
        _add_check(checks, "processed.virtual_task_count_is_149", audit.get("virtual_task_count") == 149, audit.get("virtual_task_count"))
        _add_check(checks, "processed.missing_counts_expected", audit.get("missing_weight_count") == 14 and audit.get("missing_volume_count") == 16)

    for problem in ("q1", "q2", "q3"):
        problem_dir = output_root / problem
        _validate_problem_outputs(problem_dir, problem, checks)

    q2_green_path = output_root / "q2" / "green_task_service.csv"
    if q2_green_path.exists():
        green_df = pd.read_csv(q2_green_path)
        policy_ok = bool(green_df.empty or green_df["policy_feasible"].astype(bool).all())
        _add_check(checks, "q2.green_task_service_all_policy_feasible", policy_ok, {"rows": int(len(green_df))})

    q3_event_path = output_root / "q3" / "event_response_table.json"
    q3_stop_path = output_root / "q3" / "stop_table.csv"
    if q3_event_path.exists() and q3_stop_path.exists():
        rows = json.loads(q3_event_path.read_text(encoding="utf-8"))
        stop_count = len(pd.read_csv(q3_stop_path))
        metric_ok = True
        bad_rows = []
        for row in rows:
            changed_tasks = int(row.get("event_changed_task_count", row.get("changed_task_count", 0)))
            changed_pieces = int(row.get("event_changed_piece_count", row.get("changed_piece_count", 0)))
            if changed_tasks > stop_count or changed_pieces < changed_tasks:
                metric_ok = False
                bad_rows.append(row.get("event_id"))
        _add_check(checks, "q3.event_metrics_reasonable", metric_ok, {"bad_events": bad_rows, "stop_count": stop_count})

    q3_stability_path = output_root / "q3" / "stability_summary.json"
    q3_summary_path = output_root / "q3" / "summary_metrics.json"
    if q3_event_path.exists() and q3_stability_path.exists() and q3_summary_path.exists():
        rows = json.loads(q3_event_path.read_text(encoding="utf-8"))
        stability = _read_json(q3_stability_path)
        summary = _read_json(q3_summary_path)
        event_count_ok = int(stability.get("event_count", -1)) == len(rows)
        _add_check(
            checks,
            "q3.stability_event_count_matches_event_table",
            event_count_ok,
            {"stability_event_count": stability.get("event_count"), "event_rows": len(rows)},
        )
        if rows and "event_delta_cost" in rows[0]:
            scoped_ok = all(row.get("metric_scope") == "per_event_delta_vs_pre_event_plan" for row in rows)
            _add_check(checks, "q3.event_rows_have_explicit_metric_scope", scoped_ok)
            cumulative_delta = sum(float(row.get("event_delta_cost", 0.0)) for row in rows)
            _add_check(
                checks,
                "q3.cumulative_delta_cost_matches_stability",
                abs(cumulative_delta - float(stability.get("cumulative_delta_cost", 0.0))) <= 1e-6,
                {"event_sum": cumulative_delta, "stability": stability.get("cumulative_delta_cost")},
            )
            _add_check(
                checks,
                "q3.final_total_cost_matches_summary_metrics",
                abs(float(stability.get("final_total_cost", 0.0)) - float(summary.get("total_cost", 0.0))) <= 1e-6,
                {"stability_final_total_cost": stability.get("final_total_cost"), "summary_total_cost": summary.get("total_cost")},
            )
            _add_check(
                checks,
                "q3.cumulative_delta_cost_telescopes",
                abs(float(stability.get("cumulative_delta_cost_consistency_error", 0.0))) <= 1e-6,
                {"error": stability.get("cumulative_delta_cost_consistency_error")},
            )

    scanned_files = [
        path
        for root in (processed_dir, output_root)
        if root.exists()
        for path in root.rglob("*")
        if path.is_file() and not (root == output_root and output_root / "runs" in path.parents)
    ]
    leaking_files = [
        str(path.relative_to(project_root))
        for path in scanned_files
        if _contains_absolute_or_private_path(path, project_root)
    ]
    _add_check(checks, "outputs.no_absolute_or_private_paths", not leaking_files, {"files": leaking_files[:20]})

    passed = all(check["passed"] for check in checks)
    report = {
        "is_valid": passed,
        "passed_count": sum(1 for check in checks if check["passed"]),
        "failed_count": sum(1 for check in checks if not check["passed"]),
        "checks": checks,
    }
    if write_report:
        target = ensure_dir(output_root) / "final_validation_report.json"
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        report["report_path"] = str(target.relative_to(project_root))
    return report
