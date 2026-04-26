from __future__ import annotations

from typing import Any


COUNT_METRICS = [
    "changed_task_count",
    "changed_piece_count",
    "changed_route_count",
    "new_route_count",
    "new_task_count",
]

SUM_METRICS = [
    "existing_task_eta_change_total",
    "existing_task_service_start_change_total",
    "new_task_eta_total",
]

RATE_METRICS = [
    "stable_task_rate",
]

EVENT_SCOPE = "per_event_delta_vs_pre_event_plan"


def is_globally_feasible(solution) -> bool:
    return (
        not solution.meta.get("missing_piece_ids", [])
        and not solution.meta.get("duplicate_piece_ids", [])
        and not solution.meta.get("fleet_violations", {})
        and not solution.meta.get("route_violation_codes", {})
        and not solution.meta.get("assignment_failed", False)
    )


def build_event_response_row(event, before_solution, after_solution, direct_solution=None) -> dict[str, Any]:
    post_plan_change_cost = float(after_solution.meta.get("plan_change_cost", 0.0))
    row: dict[str, Any] = {
        "event_id": event.event_id,
        "event_type": event.event_type.value,
        "event_time_min": event.event_time_min,
        "metric_scope": EVENT_SCOPE,
        "pre_event_total_cost": before_solution.total_cost,
        "post_event_total_cost": after_solution.total_cost,
        "event_delta_cost": after_solution.total_cost - before_solution.total_cost,
        "post_event_plan_change_cost": post_plan_change_cost,
        "post_event_objective_cost": after_solution.total_cost + post_plan_change_cost,
        "event_delta_objective_cost": after_solution.total_cost + post_plan_change_cost - before_solution.total_cost,
        "pre_event_route_count": len(before_solution.routes),
        "post_event_route_count": len(after_solution.routes),
        "event_delta_route_count": len(after_solution.routes) - len(before_solution.routes),
        "post_event_total_emission": after_solution.total_emission,
        "post_event_globally_feasible": is_globally_feasible(after_solution),
    }
    for key in COUNT_METRICS:
        row[f"event_{key}"] = int(after_solution.meta.get(key, 0))
    for key in SUM_METRICS:
        row[f"event_{key}"] = float(after_solution.meta.get(key, 0.0))
    for key in RATE_METRICS:
        row[f"event_{key}"] = float(after_solution.meta.get(key, 0.0))
    new_task_count = row["event_new_task_count"]
    row["event_new_task_eta_avg"] = (
        row["event_new_task_eta_total"] / new_task_count if new_task_count else 0.0
    )
    if direct_solution is not None:
        direct_plan_change_cost = float(direct_solution.meta.get("plan_change_cost", 0.0))
        row["direct_event_total_cost"] = direct_solution.total_cost
        row["direct_event_delta_cost"] = direct_solution.total_cost - before_solution.total_cost
        row["direct_event_plan_change_cost"] = direct_plan_change_cost
        row["direct_event_objective_cost"] = direct_solution.total_cost + direct_plan_change_cost
        row["direct_event_delta_objective_cost"] = (
            direct_solution.total_cost + direct_plan_change_cost - before_solution.total_cost
        )
        row["reoptimization_delta_cost"] = after_solution.total_cost - direct_solution.total_cost
        row["reoptimization_delta_objective_cost"] = (
            after_solution.total_cost + post_plan_change_cost
            - direct_solution.total_cost
            - direct_plan_change_cost
        )
        row["event_frozen_task_count"] = int(direct_solution.meta.get("frozen_task_count", 0))
    return row


def build_stability_summary(initial_solution, final_solution, event_rows: list[dict[str, Any]]) -> dict[str, Any]:
    cumulative_delta_cost = sum(float(row.get("event_delta_cost", 0.0)) for row in event_rows)
    cumulative_abs_delta_cost = sum(abs(float(row.get("event_delta_cost", 0.0))) for row in event_rows)
    summary: dict[str, Any] = {
        "event_metric_scope": EVENT_SCOPE,
        "event_count": len(event_rows),
        "initial_total_cost": initial_solution.total_cost,
        "final_total_cost": final_solution.total_cost,
        "final_minus_initial_cost": final_solution.total_cost - initial_solution.total_cost,
        "cumulative_delta_cost": cumulative_delta_cost,
        "cumulative_abs_delta_cost": cumulative_abs_delta_cost,
        "cumulative_delta_cost_consistency_error": (
            cumulative_delta_cost - (final_solution.total_cost - initial_solution.total_cost)
        ),
        "initial_route_count": len(initial_solution.routes),
        "final_route_count": len(final_solution.routes),
        "final_route_count_delta": len(final_solution.routes) - len(initial_solution.routes),
        "final_total_emission": final_solution.total_emission,
        "final_used_vehicle_count": dict(final_solution.used_vehicle_count),
        "final_globally_feasible": is_globally_feasible(final_solution),
    }
    if event_rows and "direct_event_delta_cost" in event_rows[0]:
        summary["cumulative_direct_event_delta_cost"] = sum(
            float(row.get("direct_event_delta_cost", 0.0)) for row in event_rows
        )
        summary["cumulative_reoptimization_delta_cost"] = sum(
            float(row.get("reoptimization_delta_cost", 0.0)) for row in event_rows
        )
        summary["cumulative_delta_objective_cost"] = sum(
            float(row.get("event_delta_objective_cost", 0.0)) for row in event_rows
        )
    for key in COUNT_METRICS + SUM_METRICS:
        summary[f"cumulative_{key}"] = sum(float(row.get(f"event_{key}", 0.0)) for row in event_rows)
        summary[f"max_event_{key}"] = max((float(row.get(f"event_{key}", 0.0)) for row in event_rows), default=0.0)
    if event_rows:
        rates = [float(row.get("event_stable_task_rate", 0.0)) for row in event_rows]
        summary["average_event_stable_task_rate"] = sum(rates) / len(rates)
        summary["min_event_stable_task_rate"] = min(rates)
        summary["last_event_id"] = event_rows[-1]["event_id"]
    else:
        summary["average_event_stable_task_rate"] = 1.0
        summary["min_event_stable_task_rate"] = 1.0
        summary["last_event_id"] = None
    cumulative_new_task_count = float(summary.get("cumulative_new_task_count", 0.0))
    summary["cumulative_new_task_eta_avg"] = (
        float(summary["cumulative_new_task_eta_total"]) / cumulative_new_task_count
        if cumulative_new_task_count
        else 0.0
    )
    return summary


def attach_q3_metric_scope(final_solution, stability_summary: dict[str, Any]) -> None:
    final_solution.meta["dynamic_metric_scope"] = (
        "Unprefixed dynamic meta fields describe the last replanning event only; "
        "q3_stability_summary contains cumulative and final metrics."
    )
    final_solution.meta["q3_stability_summary"] = stability_summary
