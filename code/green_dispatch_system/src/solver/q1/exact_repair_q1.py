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


def exact_repair_small_routes(
    routes: list[RouteDraft],
    context: EvalContext,
    config: dict,
    policy_context: PolicyContext | None = None,
) -> list[RouteDraft]:
    limit = int(config["solver"]["exact_repair_route_size_limit"])
    max_evaluations = int(config["solver"].get("exact_repair_max_evaluations_per_route", 30000))
    repaired = clone_routes(routes)
    grid = int(config["solver"]["departure_grid_min"])
    full_departure_grid = bool(config["solver"].get("exact_repair_full_departure_grid", False))
    departure_window = int(config["solver"].get("exact_repair_departure_window_min", 30))
    full_departure_candidates = list(range(0, 721, grid))

    def departure_candidates_for(route: RouteDraft) -> list[int]:
        if full_departure_grid:
            return full_departure_candidates
        lower = max(0, int(route.departure_min) - departure_window)
        upper = min(720, int(route.departure_min) + departure_window)
        candidates = {0, int(route.departure_min)}
        candidates.update(range(lower, upper + 1, grid))
        if policy_context and policy_context.enabled and route.vehicle_type_id.startswith("F"):
            candidates.add(policy_context.fuel_forbid_before_min)
        return sorted(departure for departure in candidates if 0 <= departure <= 720)

    for route in repaired:
        if not route.task_sequence or len(route.task_sequence) > limit:
            continue
        departure_candidates = departure_candidates_for(route)
        estimated_evaluations = math.factorial(len(route.task_sequence)) * len(context.vehicles) * len(departure_candidates)
        if estimated_evaluations > max_evaluations:
            continue
        best_route = route.clone()
        best_objective = math.inf
        for perm in itertools.permutations(route.task_sequence):
            for vehicle_type_id in context.vehicles:
                for departure in departure_candidates:
                    candidate = RouteDraft(
                        route_id=route.route_id,
                        vehicle_type_id=vehicle_type_id,
                        departure_min=departure,
                        task_sequence=list(perm),
                    )
                    candidate_eval = evaluate_solution([candidate], context, "exact_repair", "q1", policy_context=policy_context)
                    objective = _objective(candidate_eval)
                    if objective < best_objective:
                        best_objective = objective
                        best_route = candidate
        route.vehicle_type_id = best_route.vehicle_type_id
        route.departure_min = best_route.departure_min
        route.task_sequence = best_route.task_sequence
    return repaired
