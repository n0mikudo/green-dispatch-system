from __future__ import annotations

from src.core.models import EvalContext, PolicyContext, RouteDraft, StaticSolution
from src.eval.route_evaluator import evaluate_route
from src.solver.common.solution_ops import append_new_route, clone_routes
from src.solver.common.solution_ops import remove_task_ids
from src.solver.q1.alns_q1 import _greedy_repair
from .policy_rules import find_policy_violating_tasks


def delay_fuel_green_routes_after_forbid(
    routes: list[RouteDraft],
    context: EvalContext,
    policy_context: PolicyContext,
) -> list[RouteDraft]:
    delayed = clone_routes(routes)
    for route in delayed:
        if not route.vehicle_type_id.startswith("F"):
            continue
        if not any(context.tasks[task_id].is_green for task_id in route.task_sequence if task_id in context.tasks):
            continue
        route_plan = evaluate_route(route, context, policy_context=policy_context)
        if "POLICY_GREEN_FUEL_BEFORE_16" in route_plan.violation_codes:
            route.departure_min = max(route.departure_min, policy_context.fuel_forbid_before_min)
    return delayed


def rebuild_green_tasks_on_electric_routes(
    routes: list[RouteDraft],
    green_task_ids: list[str],
    context: EvalContext,
    policy_context: PolicyContext,
) -> list[RouteDraft]:
    working_routes, removed_tasks = remove_task_ids(routes, set(green_task_ids))
    for task_id in removed_tasks:
        best_candidate = None
        best_delta = float("inf")
        for route_idx, route in enumerate(working_routes):
            if not route.vehicle_type_id.startswith("E"):
                continue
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
        if best_candidate is None:
            for vehicle_type_id in sorted(context.vehicles):
                if not vehicle_type_id.startswith("E"):
                    continue
                candidate = append_new_route(working_routes, vehicle_type_id, 0, [task_id])
                route_plan = evaluate_route(candidate[-1], context, policy_context=policy_context)
                if route_plan.violation_codes:
                    continue
                if route_plan.cost_breakdown.total_cost < best_delta:
                    best_delta = route_plan.cost_breakdown.total_cost
                    best_candidate = candidate
        if best_candidate is None:
            best_candidate = append_new_route(working_routes, "F3000", policy_context.fuel_forbid_before_min, [task_id])
        working_routes = best_candidate
    return working_routes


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
    delayed_routes = delay_fuel_green_routes_after_forbid(routes, context, policy_context)
    delayed_solution_violations = set()
    for delayed_route in delayed_routes:
        delayed_plan = evaluate_route(delayed_route, context, policy_context=policy_context)
        if "POLICY_GREEN_FUEL_BEFORE_16" in delayed_plan.violation_codes:
            delayed_solution_violations.update(stop.task_id for stop in delayed_plan.stops if context.tasks[stop.task_id].is_green)
    if not delayed_solution_violations:
        return delayed_routes

    partial_routes, removed_tasks = remove_task_ids(delayed_routes, remove_ids | delayed_solution_violations)
    partial_routes = rebuild_green_tasks_on_electric_routes(partial_routes, removed_tasks, context, policy_context)
    lingering_violations = []
    for route in partial_routes:
        route_plan = evaluate_route(route, context, policy_context=policy_context)
        if "POLICY_GREEN_FUEL_BEFORE_16" in route_plan.violation_codes:
            lingering_violations.extend(stop.task_id for stop in route_plan.stops if context.tasks[stop.task_id].is_green)
    if lingering_violations:
        partial_routes, removed_tasks = remove_task_ids(partial_routes, set(lingering_violations))
        return _greedy_repair(partial_routes, removed_tasks, context, policy_context)
    return partial_routes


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

        for vehicle_type_id, vehicle in sorted(context.vehicles.items()):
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
