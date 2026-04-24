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
    repaired = clone_routes(routes)
    grid = int(config["solver"]["departure_grid_min"])

    for route in repaired:
        if not route.task_sequence or len(route.task_sequence) > limit:
            continue
        best_route = route.clone()
        best_objective = math.inf
        for perm in itertools.permutations(route.task_sequence):
            for vehicle_type_id in context.vehicles:
                for departure in range(0, 721, grid):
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

