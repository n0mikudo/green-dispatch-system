from __future__ import annotations

import itertools
import math

from src.core.models import EvalContext, PolicyContext, RouteDraft
from src.eval.feasibility import evaluate_solution
from src.solver.common.solution_ops import clone_routes


def _objective(solution) -> float:
    meta = solution.meta
    return (
        solution.total_cost
        + 1_000_000.0 * len(meta.get("missing_piece_ids", []))
        + 1_000_000.0 * len(meta.get("duplicate_piece_ids", []))
        + 500_000.0 * sum(meta.get("fleet_violations", {}).values())
        + 100_000.0 * sum(len(values) for values in meta.get("route_violation_codes", {}).values())
    )


def optimize_departure_times(
    routes: list[RouteDraft],
    context: EvalContext,
    config: dict,
    policy_context: PolicyContext | None = None,
) -> list[RouteDraft]:
    grid = int(config["solver"]["departure_grid_min"])
    optimized = clone_routes(routes)
    for route in optimized:
        if not route.task_sequence:
            continue
        best_departure = route.departure_min
        best_objective = math.inf
        for departure in range(0, 721, grid):
            route.departure_min = departure
            route_eval = evaluate_solution([route], context, "dep_opt", "q1", policy_context=policy_context)
            objective = _objective(route_eval)
            if objective < best_objective:
                best_departure = departure
                best_objective = objective
        route.departure_min = best_departure
    return optimized


def reassign_vehicle_types(
    routes: list[RouteDraft],
    context: EvalContext,
    policy_context: PolicyContext | None = None,
) -> list[RouteDraft]:
    optimized = clone_routes(routes)
    for route in optimized:
        best_vehicle = route.vehicle_type_id
        best_objective = math.inf
        for vehicle_type_id in context.vehicles:
            route.vehicle_type_id = vehicle_type_id
            route_eval = evaluate_solution([route], context, "veh_reassign", "q1", policy_context=policy_context)
            objective = _objective(route_eval)
            if objective < best_objective:
                best_objective = objective
                best_vehicle = vehicle_type_id
        route.vehicle_type_id = best_vehicle
    return optimized


def two_opt_routes(
    routes: list[RouteDraft],
    context: EvalContext,
    policy_context: PolicyContext | None = None,
) -> list[RouteDraft]:
    improved = clone_routes(routes)
    for route in improved:
        if len(route.task_sequence) < 4:
            continue
        current_best = evaluate_solution([route], context, "two_opt", "q1", policy_context=policy_context)
        current_objective = _objective(current_best)
        best_seq = list(route.task_sequence)
        for i in range(0, len(route.task_sequence) - 2):
            for j in range(i + 2, len(route.task_sequence) + 1):
                candidate_seq = (
                    route.task_sequence[:i]
                    + list(reversed(route.task_sequence[i:j]))
                    + route.task_sequence[j:]
                )
                candidate_route = RouteDraft(
                    route_id=route.route_id,
                    vehicle_type_id=route.vehicle_type_id,
                    departure_min=route.departure_min,
                    task_sequence=candidate_seq,
                )
                candidate_eval = evaluate_solution([candidate_route], context, "two_opt_candidate", "q1", policy_context=policy_context)
                objective = _objective(candidate_eval)
                if objective + 1e-9 < current_objective:
                    current_objective = objective
                    best_seq = candidate_seq
        route.task_sequence = best_seq
    return improved


def relocate_and_swap(
    routes: list[RouteDraft],
    context: EvalContext,
    policy_context: PolicyContext | None = None,
) -> list[RouteDraft]:
    best_routes = clone_routes(routes)
    best_eval = evaluate_solution(best_routes, context, "ls_eval", "q1", policy_context=policy_context)
    best_objective = _objective(best_eval)

    route_pairs = list(itertools.combinations(range(len(best_routes)), 2))
    for r1_idx, r2_idx in route_pairs:
        if r1_idx >= len(best_routes) or r2_idx >= len(best_routes):
            continue
        route1 = best_routes[r1_idx]
        route2 = best_routes[r2_idx]
        for i, task1 in enumerate(route1.task_sequence):
            for j, task2 in enumerate(route2.task_sequence):
                candidate = clone_routes(best_routes)
                candidate[r1_idx].task_sequence[i] = task2
                candidate[r2_idx].task_sequence[j] = task1
                candidate_eval = evaluate_solution(candidate, context, "swap_eval", "q1", policy_context=policy_context)
                objective = _objective(candidate_eval)
                if objective + 1e-9 < best_objective:
                    best_routes = candidate
                    best_objective = objective

        route1 = best_routes[r1_idx]
        route2 = best_routes[r2_idx]
        for i in range(len(route1.task_sequence)):
            for insert_pos in range(len(route2.task_sequence) + 1):
                candidate = clone_routes(best_routes)
                moved = candidate[r1_idx].task_sequence.pop(i)
                candidate[r2_idx].task_sequence.insert(insert_pos, moved)
                candidate_eval = evaluate_solution(candidate, context, "relocate_eval", "q1", policy_context=policy_context)
                objective = _objective(candidate_eval)
                if objective + 1e-9 < best_objective:
                    best_routes = [route for route in candidate if route.task_sequence]
                    best_objective = objective
    return best_routes


def run_local_search(
    routes: list[RouteDraft],
    context: EvalContext,
    config: dict,
    policy_context: PolicyContext | None = None,
) -> list[RouteDraft]:
    routes = two_opt_routes(routes, context, policy_context=policy_context)
    routes = relocate_and_swap(routes, context, policy_context=policy_context)
    routes = reassign_vehicle_types(routes, context, policy_context=policy_context)
    routes = optimize_departure_times(routes, context, config, policy_context=policy_context)
    return routes
