from __future__ import annotations

from src.core.models import EvalContext, PolicyContext, RouteDraft, StaticSolution
from src.eval.route_evaluator import evaluate_route
from src.solver.common.solution_ops import append_new_route, clone_routes
from src.solver.common.solution_ops import remove_task_ids
from src.solver.q1.alns_q1 import _greedy_repair
from .policy_rules import find_policy_violating_tasks


def targeted_policy_repair(
    warm_start_solution: StaticSolution,
    context: EvalContext,
    policy_context: PolicyContext,
) -> list[RouteDraft]:
    routes = [
        RouteDraft(
            route_id=route.route_id,
            vehicle_type_id=route.vehicle_type_id,
            departure_min=int(route.departure_min),
            task_sequence=list(route.task_sequence),
        )
        for route in warm_start_solution.routes
    ]
    violating_tasks = set(find_policy_violating_tasks(warm_start_solution, context, policy_context))
    if not violating_tasks:
        return routes

    # Also remove nearby green tasks on the same route to allow route reorganization.
    extra_remove: set[str] = set()
    for route in warm_start_solution.routes:
        route_violation_tasks = {stop.task_id for stop in route.stops if stop.task_id in violating_tasks}
        if route_violation_tasks:
            for task_id in route.task_sequence:
                if context.tasks[task_id].is_green:
                    extra_remove.add(task_id)
    remove_ids = violating_tasks | extra_remove
    partial_routes, removed_tasks = remove_task_ids(routes, remove_ids)
    repaired_routes = _greedy_repair(partial_routes, removed_tasks, context, policy_context)
    return repaired_routes


def enforce_policy_feasibility(
    routes: list[RouteDraft],
    context: EvalContext,
    policy_context: PolicyContext,
) -> list[RouteDraft]:
    working_routes = clone_routes(routes)
    violating_task_ids = []
    for route in working_routes:
        route_plan = evaluate_route(route, context, policy_context=policy_context)
        if "POLICY_GREEN_FUEL_BEFORE_16" in route_plan.violation_codes:
            for stop in route_plan.stops:
                task = context.tasks[stop.task_id]
                if task.is_green and stop.arrival_min < policy_context.fuel_forbid_before_min:
                    violating_task_ids.append(stop.task_id)

    if not violating_task_ids:
        return working_routes

    working_routes, removed_tasks = remove_task_ids(working_routes, set(violating_task_ids))
    for task_id in removed_tasks:
        best_candidate = None
        best_delta = float("inf")
        for route_idx, route in enumerate(working_routes):
            base_plan = evaluate_route(route, context, policy_context=policy_context)
            for position in range(len(route.task_sequence) + 1):
                candidate = clone_routes(working_routes)
                candidate[route_idx].task_sequence.insert(position, task_id)
                route_plan = evaluate_route(candidate[route_idx], context, policy_context=policy_context)
                if route_plan.violation_codes:
                    continue
                delta = route_plan.cost_breakdown.total_cost - base_plan.cost_breakdown.total_cost
                if delta < best_delta:
                    best_delta = delta
                    best_candidate = candidate

        for vehicle_type_id, vehicle in context.vehicles.items():
            departure = 0 if vehicle.energy_type.value == "electric" else policy_context.fuel_forbid_before_min
            candidate = append_new_route(working_routes, vehicle_type_id, departure, [task_id])
            route_plan = evaluate_route(candidate[-1], context, policy_context=policy_context)
            if route_plan.violation_codes:
                continue
            delta = route_plan.cost_breakdown.total_cost
            if delta < best_delta:
                best_delta = delta
                best_candidate = candidate

        if best_candidate is None:
            raise RuntimeError(f"Failed to enforce policy feasibility for task {task_id}")
        working_routes = best_candidate

    return working_routes
