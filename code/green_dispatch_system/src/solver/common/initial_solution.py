from __future__ import annotations

import math
from collections import defaultdict

from src.core.models import EvalContext, PolicyContext, RouteDraft
from src.eval.route_evaluator import evaluate_route
from src.solver.common.solution_ops import clone_routes, next_route_id


def _route_objective(solution) -> float:
    meta = getattr(solution, "meta", {})
    return (
        solution.cost_breakdown.total_cost
        + 1_000_000.0 * len(meta.get("missing_piece_ids", []))
        + 1_000_000.0 * len(meta.get("duplicate_piece_ids", []))
        + 500_000.0 * sum(meta.get("fleet_violations", {}).values())
        + 100_000.0 * len(getattr(solution, "violation_codes", []))
    )


def _ordered_task_ids(context: EvalContext, mode: str) -> list[str]:
    task_ids = list(context.tasks.keys())
    if mode == "spacetime_greedy":
        task_ids.sort(
            key=lambda tid: (
                context.tasks[tid].tw_start_min,
                context.distance_matrix[0][context.tasks[tid].customer_id],
            )
        )
    elif mode == "heavy_customer_first":
        customer_weight = defaultdict(float)
        for task in context.tasks.values():
            customer_weight[task.customer_id] += task.weight
        task_ids.sort(
            key=lambda tid: (
                -customer_weight[context.tasks[tid].customer_id],
                context.tasks[tid].tw_start_min,
                -context.tasks[tid].weight,
            )
        )
    else:
        task_ids.sort(
            key=lambda tid: (
                context.distance_matrix[0][context.tasks[tid].customer_id],
                context.tasks[tid].tw_start_min,
            )
        )
    return task_ids


def _route_load(route: RouteDraft, context: EvalContext) -> tuple[float, float]:
    return (
        sum(context.tasks[task_id].weight for task_id in route.task_sequence),
        sum(context.tasks[task_id].volume for task_id in route.task_sequence),
    )


def _append_score(route: RouteDraft, task_id: str, context: EvalContext) -> float:
    task = context.tasks[task_id]
    if not route.task_sequence:
        distance = context.distance_matrix[0][task.customer_id]
        tw_gap = task.tw_start_min
        return distance + 0.1 * tw_gap
    last_task = context.tasks[route.task_sequence[-1]]
    distance = context.distance_matrix[last_task.customer_id][task.customer_id]
    tw_gap = abs(last_task.tw_end_min - task.tw_start_min)
    route_weight, route_volume = _route_load(route, context)
    load_pressure = max((route_weight + task.weight) / 3000.0, (route_volume + task.volume) / 15.0)
    return distance + 0.1 * tw_gap + 20.0 * load_pressure


def _best_append_candidate(routes: list[RouteDraft], task_id: str, context: EvalContext) -> list[RouteDraft]:
    task = context.tasks[task_id]
    best_route_idx = None
    best_score = float("inf")

    for route_idx, route in enumerate(routes):
        route_weight, route_volume = _route_load(route, context)
        if route_weight + task.weight > 3000.0 + 1e-9:
            continue
        if route_volume + task.volume > 15.0 + 1e-9:
            continue
        score = _append_score(route, task_id, context)
        if score < best_score:
            best_score = score
            best_route_idx = route_idx

    candidate = clone_routes(routes)
    if best_route_idx is None:
        candidate.append(
            RouteDraft(
                route_id=next_route_id(candidate),
                vehicle_type_id="F3000",
                departure_min=0,
                task_sequence=[task_id],
            )
        )
    else:
        candidate[best_route_idx].task_sequence.append(task_id)
    return candidate


def _best_slot_constrained_append(
    routes: list[RouteDraft],
    task_id: str,
    context: EvalContext,
    used_counts: dict[str, int],
    policy_context: PolicyContext | None,
) -> list[RouteDraft]:
    task = context.tasks[task_id]
    best_routes: list[RouteDraft] | None = None
    best_score = float("inf")

    for route_idx, route in enumerate(routes):
        vehicle = context.vehicles[route.vehicle_type_id]
        route_weight, route_volume = _route_load(route, context)
        if route_weight + task.weight > vehicle.capacity_weight + 1e-9:
            continue
        if route_volume + task.volume > vehicle.capacity_volume + 1e-9:
            continue
        candidate = clone_routes(routes)
        candidate[route_idx].task_sequence.append(task_id)
        route_eval = evaluate_route(candidate[route_idx], context, policy_context=policy_context)
        if route_eval.violation_codes:
            continue
        score = _append_score(candidate[route_idx], task_id, context)
        if score < best_score:
            best_score = score
            best_routes = candidate

    feasible_new_vehicle_types = [
        vehicle_type_id
        for vehicle_type_id, vehicle in context.vehicles.items()
        if task.weight <= vehicle.capacity_weight + 1e-9
        and task.volume <= vehicle.capacity_volume + 1e-9
        and used_counts.get(vehicle_type_id, 0) < vehicle.fleet_size
    ]
    feasible_new_vehicle_types.sort(
        key=lambda vehicle_type_id: (
            context.vehicles[vehicle_type_id].capacity_weight,
            context.vehicles[vehicle_type_id].capacity_volume,
            vehicle_type_id,
        )
    )

    for vehicle_type_id in feasible_new_vehicle_types:
        candidate = clone_routes(routes)
        candidate.append(
            RouteDraft(
                route_id=next_route_id(candidate),
                vehicle_type_id=vehicle_type_id,
                departure_min=0,
                task_sequence=[task_id],
            )
        )
        route_eval = evaluate_route(candidate[-1], context, policy_context=policy_context)
        if route_eval.violation_codes:
            continue
        score = _append_score(candidate[-1], task_id, context)
        if score < best_score:
            best_score = score
            best_routes = candidate

    return best_routes if best_routes is not None else routes


def _build_slot_constrained_initial_solution(
    context: EvalContext,
    mode: str,
    policy_context: PolicyContext | None,
) -> list[RouteDraft]:
    routes: list[RouteDraft] = []
    used_counts: dict[str, int] = defaultdict(int)
    for task_id in _ordered_task_ids(context, mode):
        new_routes = _best_slot_constrained_append(routes, task_id, context, used_counts, policy_context)
        if len(new_routes) == len(routes) + 1:
            used_counts[new_routes[-1].vehicle_type_id] += 1
        routes = new_routes
    return routes


def _post_optimize_route_order(
    routes: list[RouteDraft],
    context: EvalContext,
    policy_context: PolicyContext | None,
) -> list[RouteDraft]:
    optimized = clone_routes(routes)
    for route in optimized:
        route.task_sequence.sort(
            key=lambda tid: (
                context.tasks[tid].tw_start_min,
                context.distance_matrix[0][context.tasks[tid].customer_id],
            )
        )
        best_vehicle = route.vehicle_type_id
        best_objective = math.inf
        for vehicle_type_id in context.vehicles:
            route.vehicle_type_id = vehicle_type_id
            route_eval = evaluate_route(route, context, policy_context=policy_context)
            objective = _route_objective(route_eval)
            if objective < best_objective:
                best_objective = objective
                best_vehicle = vehicle_type_id
        route.vehicle_type_id = best_vehicle
    return optimized


def build_initial_solutions(
    context: EvalContext,
    config: dict,
    policy_context: PolicyContext | None = None,
) -> list[list[RouteDraft]]:
    candidates: list[list[RouteDraft]] = []
    for mode in config["solver"]["initial_solution_modes"]:
        routes = _build_slot_constrained_initial_solution(context, mode, policy_context)
        routes = _post_optimize_route_order(routes, context, policy_context)
        candidates.append(routes)
    return candidates
