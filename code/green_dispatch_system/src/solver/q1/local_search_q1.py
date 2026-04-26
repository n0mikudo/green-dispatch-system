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
    max_move_checks: int | None = None,
) -> list[RouteDraft]:
    best_routes = clone_routes(routes)
    best_eval = evaluate_solution(best_routes, context, "ls_eval", "q1", policy_context=policy_context)
    best_objective = _objective(best_eval)
    checked_moves = 0

    improved = True
    while improved:
        improved = False
        for r1_idx, r2_idx in itertools.combinations(range(len(best_routes)), 2):
            route1 = best_routes[r1_idx]
            route2 = best_routes[r2_idx]
            for i, task1 in enumerate(list(route1.task_sequence)):
                for j, task2 in enumerate(list(route2.task_sequence)):
                    candidate = clone_routes(best_routes)
                    candidate[r1_idx].task_sequence[i] = task2
                    candidate[r2_idx].task_sequence[j] = task1
                    candidate_eval = evaluate_solution(candidate, context, "swap_eval", "q1", policy_context=policy_context)
                    checked_moves += 1
                    objective = _objective(candidate_eval)
                    if objective + 1e-9 < best_objective:
                        best_routes = candidate
                        best_objective = objective
                        improved = True
                        break
                    if max_move_checks is not None and checked_moves >= max_move_checks:
                        return best_routes
                if improved:
                    break
            if improved:
                break
        if improved:
            continue

        for r1_idx, r2_idx in itertools.combinations(range(len(best_routes)), 2):
            for source_idx, target_idx in ((r1_idx, r2_idx), (r2_idx, r1_idx)):
                source_route = best_routes[source_idx]
                target_route = best_routes[target_idx]
                for i in range(len(source_route.task_sequence)):
                    for insert_pos in range(len(target_route.task_sequence) + 1):
                        candidate = clone_routes(best_routes)
                        moved = candidate[source_idx].task_sequence.pop(i)
                        candidate[target_idx].task_sequence.insert(insert_pos, moved)
                        candidate_eval = evaluate_solution(
                            candidate,
                            context,
                            "relocate_eval",
                            "q1",
                            policy_context=policy_context,
                        )
                        checked_moves += 1
                        objective = _objective(candidate_eval)
                        if objective + 1e-9 < best_objective:
                            best_routes = [route for route in candidate if route.task_sequence]
                            best_objective = objective
                            improved = True
                            break
                        if max_move_checks is not None and checked_moves >= max_move_checks:
                            return best_routes
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
    return best_routes


def merge_routes(
    routes: list[RouteDraft],
    context: EvalContext,
    policy_context: PolicyContext | None = None,
    max_merge_checks: int | None = None,
) -> list[RouteDraft]:
    best_routes = clone_routes(routes)
    best_eval = evaluate_solution(best_routes, context, "merge_eval", "q1", policy_context=policy_context)
    best_objective = _objective(best_eval)
    max_weight = max(vehicle.capacity_weight for vehicle in context.vehicles.values())
    max_volume = max(vehicle.capacity_volume for vehicle in context.vehicles.values())

    improved = True
    checked_merges = 0
    while improved:
        improved = False
        route_order = sorted(
            range(len(best_routes)),
            key=lambda idx: (
                sum(context.tasks[task_id].weight for task_id in best_routes[idx].task_sequence),
                len(best_routes[idx].task_sequence),
            ),
        )
        for source_idx in route_order:
            if source_idx >= len(best_routes):
                continue
            source = best_routes[source_idx]
            source_weight = sum(context.tasks[task_id].weight for task_id in source.task_sequence)
            source_volume = sum(context.tasks[task_id].volume for task_id in source.task_sequence)
            for target_idx in range(len(best_routes)):
                if source_idx == target_idx or target_idx >= len(best_routes):
                    continue
                target = best_routes[target_idx]
                target_weight = sum(context.tasks[task_id].weight for task_id in target.task_sequence)
                target_volume = sum(context.tasks[task_id].volume for task_id in target.task_sequence)
                if source_weight + target_weight > max_weight + 1e-9:
                    continue
                if source_volume + target_volume > max_volume + 1e-9:
                    continue
                for merged_sequence in (
                    target.task_sequence + source.task_sequence,
                    source.task_sequence + target.task_sequence,
                ):
                    candidate = clone_routes(best_routes)
                    candidate[target_idx].task_sequence = list(merged_sequence)
                    candidate[source_idx].task_sequence = []
                    candidate = [route for route in candidate if route.task_sequence]
                    candidate_eval = evaluate_solution(candidate, context, "merge_candidate", "q1", policy_context=policy_context)
                    checked_merges += 1
                    objective = _objective(candidate_eval)
                    if objective + 1e-9 < best_objective:
                        best_routes = candidate
                        best_objective = objective
                        improved = True
                        break
                    if max_merge_checks is not None and checked_merges >= max_merge_checks:
                        return best_routes
                if improved:
                    break
            if improved:
                break
    return best_routes


def cross_exchange(
    routes: list[RouteDraft],
    context: EvalContext,
    policy_context: PolicyContext | None = None,
    max_block_size: int = 2,
    max_move_checks: int | None = None,
) -> list[RouteDraft]:
    best_routes = clone_routes(routes)
    best_eval = evaluate_solution(best_routes, context, "cross_eval", "q1", policy_context=policy_context)
    best_objective = _objective(best_eval)
    checked_moves = 0

    for r1_idx, r2_idx in itertools.combinations(range(len(best_routes)), 2):
        route1 = best_routes[r1_idx]
        route2 = best_routes[r2_idx]
        if not route1.task_sequence or not route2.task_sequence:
            continue
        for len1 in range(1, min(max_block_size, len(route1.task_sequence)) + 1):
            for len2 in range(1, min(max_block_size, len(route2.task_sequence)) + 1):
                for i in range(0, len(route1.task_sequence) - len1 + 1):
                    for j in range(0, len(route2.task_sequence) - len2 + 1):
                        candidate = clone_routes(best_routes)
                        block1 = candidate[r1_idx].task_sequence[i : i + len1]
                        block2 = candidate[r2_idx].task_sequence[j : j + len2]
                        candidate[r1_idx].task_sequence = (
                            candidate[r1_idx].task_sequence[:i]
                            + block2
                            + candidate[r1_idx].task_sequence[i + len1 :]
                        )
                        candidate[r2_idx].task_sequence = (
                            candidate[r2_idx].task_sequence[:j]
                            + block1
                            + candidate[r2_idx].task_sequence[j + len2 :]
                        )
                        candidate_eval = evaluate_solution(candidate, context, "cross_candidate", "q1", policy_context=policy_context)
                        checked_moves += 1
                        objective = _objective(candidate_eval)
                        if objective + 1e-9 < best_objective:
                            best_routes = candidate
                            best_objective = objective
                            return best_routes
                        if max_move_checks is not None and checked_moves >= max_move_checks:
                            return best_routes
    return best_routes


def run_local_search(
    routes: list[RouteDraft],
    context: EvalContext,
    config: dict,
    policy_context: PolicyContext | None = None,
) -> list[RouteDraft]:
    max_merge_checks = int(config["solver"].get("local_search_max_merge_checks", 2000))
    max_move_checks = int(config["solver"].get("local_search_max_move_checks", 3000))
    max_cross_checks = int(config["solver"].get("local_search_max_cross_checks", 1000))
    routes = merge_routes(routes, context, policy_context=policy_context, max_merge_checks=max_merge_checks)
    routes = two_opt_routes(routes, context, policy_context=policy_context)
    routes = relocate_and_swap(routes, context, policy_context=policy_context, max_move_checks=max_move_checks)
    routes = cross_exchange(routes, context, policy_context=policy_context, max_move_checks=max_cross_checks)
    routes = merge_routes(routes, context, policy_context=policy_context, max_merge_checks=max_merge_checks)
    routes = reassign_vehicle_types(routes, context, policy_context=policy_context)
    routes = optimize_departure_times(routes, context, config, policy_context=policy_context)
    return routes
