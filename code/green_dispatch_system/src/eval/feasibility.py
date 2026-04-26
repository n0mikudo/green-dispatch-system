from __future__ import annotations

from collections import Counter

from src.core.models import DynamicContext, EvalContext, PolicyContext, RouteDraft, StaticSolution
from .route_evaluator import evaluate_route, iter_piece_ids_for_route


def evaluate_solution(
    routes: list[RouteDraft],
    context: EvalContext,
    solution_id: str,
    problem: str,
    policy_context: PolicyContext | None = None,
    dynamic_context: DynamicContext | None = None,
    required_piece_ids: set[str] | None = None,
    baseline_solution: StaticSolution | None = None,
) -> StaticSolution:
    route_plans = [
        evaluate_route(route, context, policy_context=policy_context, dynamic_context=dynamic_context)
        for route in routes
        if route.task_sequence
    ]

    piece_counter: Counter[str] = Counter()
    for route in routes:
        for piece_id in iter_piece_ids_for_route(route, context):
            piece_counter[piece_id] += 1

    required = required_piece_ids if required_piece_ids is not None else set(context.pieces.keys())
    missing_piece_ids = sorted(piece_id for piece_id in required if piece_counter[piece_id] == 0)
    duplicate_piece_ids = sorted(piece_id for piece_id, count in piece_counter.items() if count > 1)

    used_vehicle_count = Counter(plan.vehicle_type_id for plan in route_plans)
    fleet_violations = {
        vehicle_type_id: count
        for vehicle_type_id, count in used_vehicle_count.items()
        if count > context.vehicles[vehicle_type_id].fleet_size
    }

    total_cost = sum(plan.cost_breakdown.total_cost for plan in route_plans)
    total_emission = sum(plan.cost_breakdown.total_emission_kg for plan in route_plans)

    meta = {
        "missing_piece_ids": missing_piece_ids,
        "duplicate_piece_ids": duplicate_piece_ids,
        "fleet_violations": fleet_violations,
        "route_violation_codes": {plan.route_id: plan.violation_codes for plan in route_plans if plan.violation_codes},
    }

    if baseline_solution is not None:
        baseline_piece_to_route = {}
        baseline_piece_to_arrival = {}
        baseline_task_to_route = {}
        baseline_task_to_arrival = {}
        baseline_task_to_service_start = {}
        baseline_route_sequences = {}
        for route in baseline_solution.routes:
            baseline_route_sequences[route.route_id] = list(route.task_sequence)
            for stop in route.stops:
                baseline_task_to_route[stop.task_id] = route.route_id
                baseline_task_to_arrival[stop.task_id] = stop.arrival_min
                baseline_task_to_service_start[stop.task_id] = stop.service_start_min
                for piece_id in context.tasks[stop.task_id].piece_ids:
                    baseline_piece_to_route[piece_id] = route.route_id
                    baseline_piece_to_arrival[piece_id] = stop.arrival_min
        changed_task_ids: set[str] = set()
        changed_piece_count = 0
        existing_task_eta_change_total = 0.0
        existing_task_service_start_change_total = 0.0
        new_task_ids: set[str] = set()
        new_task_eta_total = 0.0
        new_route_ids = set(plan.route_id for plan in route_plans) - set(baseline_solution.route_ids)
        unchanged_existing_task_count = 0
        for route in route_plans:
            for stop in route.stops:
                if stop.task_id in baseline_task_to_route:
                    if baseline_task_to_route.get(stop.task_id) != route.route_id:
                        changed_task_ids.add(stop.task_id)
                    else:
                        unchanged_existing_task_count += 1
                    existing_task_eta_change_total += abs(stop.arrival_min - baseline_task_to_arrival[stop.task_id])
                    existing_task_service_start_change_total += abs(
                        stop.service_start_min - baseline_task_to_service_start[stop.task_id]
                    )
                else:
                    new_task_ids.add(stop.task_id)
                    new_task_eta_total += stop.arrival_min
                for piece_id in context.tasks[stop.task_id].piece_ids:
                    if piece_id in baseline_piece_to_route and baseline_piece_to_route.get(piece_id) != route.route_id:
                        changed_piece_count += 1
        meta["plan_change_cost"] = (
            (dynamic_context.stability_weight if dynamic_context else 0.0) * len(changed_task_ids)
            + (dynamic_context.eta_change_weight if dynamic_context else 0.0) * existing_task_eta_change_total
            + (dynamic_context.new_vehicle_weight if dynamic_context else 0.0) * len(new_route_ids)
        )
        meta["changed_task_count"] = len(changed_task_ids)
        meta["changed_piece_count"] = changed_piece_count
        meta["existing_task_eta_change_total"] = existing_task_eta_change_total
        meta["existing_task_service_start_change_total"] = existing_task_service_start_change_total
        meta["new_task_count"] = len(new_task_ids)
        meta["new_task_eta_total"] = new_task_eta_total
        meta["new_task_eta_avg"] = new_task_eta_total / len(new_task_ids) if new_task_ids else 0.0
        meta["eta_change_total"] = existing_task_eta_change_total
        meta["new_route_count"] = len(new_route_ids)
        changed_route_ids = {
            route.route_id
            for route in route_plans
            if baseline_route_sequences.get(route.route_id) != list(route.task_sequence)
        }
        meta["changed_route_count"] = len(changed_route_ids)
        existing_task_count = len(baseline_task_to_route)
        meta["stable_task_rate"] = unchanged_existing_task_count / existing_task_count if existing_task_count else 1.0

    return StaticSolution(
        solution_id=solution_id,
        problem=problem,
        routes=route_plans,
        total_cost=total_cost,
        total_emission=total_emission,
        used_vehicle_count=dict(used_vehicle_count),
        route_ids=[plan.route_id for plan in route_plans],
        meta=meta,
    )
