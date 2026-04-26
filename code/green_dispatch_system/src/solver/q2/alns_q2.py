from __future__ import annotations

import copy

from src.core.models import EvalContext, StaticSolution
from src.eval.feasibility import evaluate_solution
from src.solver.q2.warm_start_q2 import solution_to_route_drafts
from src.solver.q1.alns_q1 import solve_q1
from .policy_rules import build_policy_context, find_policy_violating_tasks
from .targeted_repair_q2 import enforce_policy_feasibility, targeted_policy_repair


def _is_globally_feasible(solution: StaticSolution) -> bool:
    return (
        not solution.meta.get("fleet_violations", {})
        and not solution.meta.get("route_violation_codes", {})
        and not solution.meta.get("assignment_failed", False)
    )


def _green_service_counts(solution: StaticSolution, context: EvalContext, policy_forbid_min: int) -> dict:
    green_rows = []
    for route in solution.routes:
        for stop in route.stops:
            task = context.tasks.get(stop.task_id)
            if task is None or not task.is_green:
                continue
            green_rows.append((route.vehicle_type_id, stop.arrival_min))
    return {
        "green_task_service_count": len(green_rows),
        "green_task_by_electric_count": sum(1 for vehicle_type_id, _arrival in green_rows if vehicle_type_id.startswith("E")),
        "green_task_by_fuel_after_forbid_count": sum(
            1 for vehicle_type_id, arrival in green_rows if vehicle_type_id.startswith("F") and arrival >= policy_forbid_min
        ),
        "green_task_by_fuel_before_forbid_count": sum(
            1 for vehicle_type_id, arrival in green_rows if vehicle_type_id.startswith("F") and arrival < policy_forbid_min
        ),
    }


def solve_q2(
    context: EvalContext,
    config: dict,
    warm_start_solution: StaticSolution,
    solution_id: str = "q2_best",
) -> StaticSolution:
    policy_context = build_policy_context(config)
    warm_violating_tasks = find_policy_violating_tasks(warm_start_solution, context, policy_context)
    if bool(config.get("policy", {}).get("targeted_repair_enabled", True)):
        repaired_start = targeted_policy_repair(warm_start_solution, context, policy_context)
        repair_mode = "targeted_repair"
    else:
        repaired_start = solution_to_route_drafts(warm_start_solution)
        repair_mode = "warm_start_without_targeted_repair"
    repaired_eval = evaluate_solution(repaired_start, context, f"{solution_id}_repaired_start", "q2", policy_context)
    repaired_violations = find_policy_violating_tasks(repaired_eval, context, policy_context)
    q2_solution = solve_q1(
        context=context,
        config=config,
        policy_context=policy_context,
        solution_id=solution_id,
        initial_routes=repaired_start,
        problem="q2",
    )

    final_solution_source = "warm_start_repaired_alns"
    if not _is_globally_feasible(q2_solution):
        feasible_routes = enforce_policy_feasibility(solution_to_route_drafts(q2_solution), context, policy_context)
        retry_config = copy.deepcopy(config)
        retry_config["solver"]["alns_iterations"] = max(3, int(config["solver"]["alns_iterations"]))
        q2_solution = solve_q1(
            context=context,
            config=retry_config,
            policy_context=policy_context,
            solution_id=solution_id,
            initial_routes=feasible_routes,
            problem="q2",
        )
        final_solution_source = "policy_enforced_retry"

    if not _is_globally_feasible(q2_solution):
        scratch_config = copy.deepcopy(config)
        scratch_config["solver"]["alns_iterations"] = max(5, int(config["solver"]["alns_iterations"]))
        scratch_solution = solve_q1(
            context=context,
            config=scratch_config,
            policy_context=policy_context,
            solution_id=f"{solution_id}_scratch",
            problem="q2",
        )
        if _is_globally_feasible(scratch_solution):
            q2_solution = scratch_solution
            final_solution_source = "scratch_fallback"

    q2_solution.meta["warm_start_solution_id"] = warm_start_solution.solution_id
    q2_solution.meta["policy_repair_diagnostics"] = {
        "warm_start_solution_id": warm_start_solution.solution_id,
        "warm_start_cost": warm_start_solution.total_cost,
        "warm_start_emission": warm_start_solution.total_emission,
        "repair_mode": repair_mode,
        "violating_green_task_count": len(warm_violating_tasks),
        "violating_green_tasks": warm_violating_tasks,
        "repaired_start_cost": repaired_eval.total_cost,
        "repaired_start_policy_violation_count": len(repaired_violations),
        "delayed_route_count": sum(
            1
            for warm_route, repaired_route in zip(warm_start_solution.routes, repaired_start)
            if int(warm_route.departure_min) != int(repaired_route.departure_min)
        ),
        "ev_reinserted_task_count": _green_service_counts(q2_solution, context, policy_context.fuel_forbid_before_min)[
            "green_task_by_electric_count"
        ],
        "fuel_after_16_task_count": _green_service_counts(q2_solution, context, policy_context.fuel_forbid_before_min)[
            "green_task_by_fuel_after_forbid_count"
        ],
        "fallback_used": final_solution_source == "scratch_fallback",
        "final_solution_source": final_solution_source,
        "final_solution_id": q2_solution.solution_id,
    } | _green_service_counts(q2_solution, context, policy_context.fuel_forbid_before_min)
    return q2_solution
