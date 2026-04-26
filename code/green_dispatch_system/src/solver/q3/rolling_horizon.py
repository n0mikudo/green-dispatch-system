from __future__ import annotations

import copy
from collections import Counter

from src.core.enums import EventType, TaskStatus
from src.core.models import DynamicContext, DynamicState, PolicyContext, RouteDraft
from src.eval.route_evaluator import evaluate_route
from src.solver.q1.alns_q1 import _evaluate_routes
from src.solver.q2.policy_rules import build_policy_context
from .event_handlers import (
    handle_add_order,
    handle_cancel_order,
    handle_change_address,
    handle_change_time_window,
)
from .freeze_rules import compute_frozen_task_ids
from .real_time_alns import run_real_time_alns
from .state_store import build_dynamic_state


def _infer_event_severity(event) -> str:
    event_id = str(getattr(event, "event_id", ""))
    if event_id.startswith("H"):
        return "high"
    if event_id.startswith("M"):
        return "mid"
    if event_id.startswith("L"):
        return "low"
    if event.event_type in {EventType.CANCEL_ORDER}:
        count = len(event.payload.get("raw_order_ids", []))
        if count <= 3:
            return "low"
        return "mid" if count <= 6 else "high"
    if event.event_type == EventType.ADD_ORDER:
        weight = float(event.payload.get("weight", 0.0))
        volume = float(event.payload.get("volume", 0.0))
        if weight <= 200.0 and volume <= 0.5:
            return "low"
        return "mid" if weight <= 400.0 and volume <= 1.0 else "high"
    if event.event_type in {EventType.CHANGE_TIME_WINDOW, EventType.CHANGE_ADDRESS}:
        return "mid"
    return "high"


def _solution_to_drafts(solution) -> list[RouteDraft]:
    return [
        RouteDraft(
            route_id=route.route_id,
            vehicle_type_id=route.vehicle_type_id,
            departure_min=int(route.departure_min),
            task_sequence=list(route.task_sequence),
        )
        for route in solution.routes
    ]


def _apply_event(event, context, dynamic_state) -> None:
    if event.event_type == EventType.CANCEL_ORDER:
        handle_cancel_order(event, context, dynamic_state)
    elif event.event_type == EventType.ADD_ORDER:
        handle_add_order(event, context, dynamic_state)
    elif event.event_type == EventType.CHANGE_ADDRESS:
        handle_change_address(event, context, dynamic_state)
    elif event.event_type == EventType.CHANGE_TIME_WINDOW:
        handle_change_time_window(event, context, dynamic_state)
    else:
        raise ValueError(f"Unsupported event type: {event.event_type}")


def _route_used_load(route: RouteDraft, context) -> tuple[float, float]:
    return (
        sum(context.tasks[task_id].weight for task_id in route.task_sequence if task_id in context.tasks),
        sum(context.tasks[task_id].volume for task_id in route.task_sequence if task_id in context.tasks),
    )


def _insert_dynamic_task(
    routes: list[RouteDraft],
    task_id: str,
    context,
    policy_context: PolicyContext,
    event_time_min: int,
) -> list[RouteDraft]:
    task = context.tasks[task_id]
    best_candidate: list[RouteDraft] | None = None
    best_delta = float("inf")

    for route_idx, route in enumerate(routes):
        base_plan = evaluate_route(route, context, policy_context=policy_context)
        vehicle = context.vehicles[route.vehicle_type_id]
        route_weight, route_volume = _route_used_load(route, context)
        if route_weight + task.weight > vehicle.capacity_weight + 1e-9:
            continue
        if route_volume + task.volume > vehicle.capacity_volume + 1e-9:
            continue
        for position in range(len(route.task_sequence) + 1):
            candidate = [draft.clone() for draft in routes]
            candidate[route_idx].task_sequence.insert(position, task_id)
            candidate_plan = evaluate_route(candidate[route_idx], context, policy_context=policy_context)
            if candidate_plan.violation_codes:
                continue
            delta = candidate_plan.cost_breakdown.total_cost - base_plan.cost_breakdown.total_cost
            if delta < best_delta:
                best_delta = delta
                best_candidate = candidate

    if best_candidate is not None:
        return best_candidate

    used_counts = {}
    for route in routes:
        used_counts[route.vehicle_type_id] = used_counts.get(route.vehicle_type_id, 0) + 1

    new_route_options: list[tuple[float, list[RouteDraft]]] = []
    for vehicle_type_id, vehicle in sorted(context.vehicles.items()):
        if used_counts.get(vehicle_type_id, 0) >= vehicle.fleet_size:
            continue
        if task.weight > vehicle.capacity_weight + 1e-9 or task.volume > vehicle.capacity_volume + 1e-9:
            continue
        departures = {max(event_time_min, 0)}
        if policy_context.enabled and vehicle_type_id.startswith("F") and task.is_green:
            departures = {max(policy_context.fuel_forbid_before_min, event_time_min)}
        for departure in sorted(departures):
            candidate = [draft.clone() for draft in routes]
            candidate.append(
                RouteDraft(
                    route_id=f"TMP_{task_id}",
                    vehicle_type_id=vehicle_type_id,
                    departure_min=departure,
                    task_sequence=[task_id],
                )
            )
            route_plan = evaluate_route(candidate[-1], context, policy_context=policy_context)
            if route_plan.violation_codes:
                continue
            new_route_options.append((route_plan.cost_breakdown.total_cost, candidate))

    if new_route_options:
        new_route_options.sort(key=lambda item: (item[0], item[1][-1].vehicle_type_id, item[1][-1].departure_min))
        return new_route_options[0][1]

    # Last resort: keep the task represented so downstream validation reports the real infeasibility.
    fallback_departure = (
        max(policy_context.fuel_forbid_before_min, event_time_min)
        if policy_context.enabled and task.is_green
        else max(event_time_min, 0)
    )
    fallback = [draft.clone() for draft in routes]
    fallback.append(
        RouteDraft(
            route_id=f"TMP_{task_id}",
            vehicle_type_id="F3000",
            departure_min=fallback_departure,
            task_sequence=[task_id],
        )
    )
    return fallback


def _build_dynamic_context(config: dict) -> DynamicContext:
    return DynamicContext(
        enabled=bool(config["dynamic"]["enabled"]),
        freeze_horizon_min=int(config["dynamic"]["freeze_horizon_min"]),
        committed_eta_threshold_min=int(config["dynamic"]["committed_eta_threshold_min"]),
        stability_weight=float(config["dynamic"]["stability_weight"]),
        eta_change_weight=float(config["dynamic"]["eta_change_weight"]),
        new_vehicle_weight=float(config["dynamic"]["new_vehicle_weight"]),
    )


def _build_event_pre_routes(dynamic_state: DynamicState, event, context, config: dict):
    policy_context = build_policy_context(config)
    dynamic_context = _build_dynamic_context(config)

    dynamic_state = build_dynamic_state(dynamic_state.active_solution, context, event.event_time_min)
    _apply_event(event, context, dynamic_state)
    dynamic_state.frozen_task_ids = compute_frozen_task_ids(dynamic_state, dynamic_context.freeze_horizon_min)

    base_routes = _solution_to_drafts(dynamic_state.active_solution)
    current_task_ids = {task_id for route in base_routes for task_id in route.task_sequence if task_id in context.tasks}
    dynamic_only_task_ids = {task_id for task_id in context.tasks if task_id not in current_task_ids}

    pre_routes: list[RouteDraft] = []
    for route in base_routes:
        remaining_sequence = []
        for task_id in route.task_sequence:
            if task_id not in context.tasks:
                continue
            status = dynamic_state.task_states.get(task_id, TaskStatus.ADJUSTABLE)
            if status != TaskStatus.REMOVED:
                remaining_sequence.append(task_id)
        if remaining_sequence:
            pre_routes.append(
                RouteDraft(
                    route_id=route.route_id,
                    vehicle_type_id=route.vehicle_type_id,
                    departure_min=route.departure_min,
                    task_sequence=remaining_sequence,
                )
            )

    required_piece_ids = set()
    for task_id, status in dynamic_state.task_states.items():
        if task_id not in context.tasks or status == TaskStatus.REMOVED:
            continue
        required_piece_ids.update(context.tasks[task_id].piece_ids)
    for task_id in dynamic_only_task_ids:
        required_piece_ids.update(context.tasks[task_id].piece_ids)

    for task_id in sorted(dynamic_only_task_ids):
        if task_id not in context.tasks:
            continue
        pre_routes = _insert_dynamic_task(
            pre_routes,
            task_id,
            context,
            policy_context,
            event.event_time_min,
        )

    return dynamic_state, policy_context, dynamic_context, pre_routes, required_piece_ids


def evaluate_direct_event_effect(dynamic_state: DynamicState, event, context, config: dict):
    local_context = copy.deepcopy(context)
    event_state, policy_context, dynamic_context, pre_routes, required_piece_ids = _build_event_pre_routes(
        dynamic_state,
        event,
        local_context,
        config,
    )
    fleet_assignment_mode = str(config.get("solver", {}).get("fleet_assignment_mode", "min_cost_flow"))
    if bool(config.get("dynamic", {}).get("preserve_vehicle_assignment", False)):
        fleet_assignment_mode = "fixed"
    direct_solution = _evaluate_routes(
        pre_routes,
        local_context,
        policy_context,
        "q3_direct_event",
        problem="q3",
        required_piece_ids=required_piece_ids,
        baseline_solution=event_state.active_solution,
        dynamic_context=dynamic_context,
        fleet_assignment_mode=fleet_assignment_mode,
    )
    direct_solution.meta["frozen_task_count"] = len(event_state.frozen_task_ids)
    direct_solution.meta["direct_event_only"] = True
    return direct_solution


def replan_after_event(
    dynamic_state: DynamicState,
    event,
    context,
    config: dict,
) -> DynamicState:
    previous_event_log = list(dynamic_state.event_log)
    dynamic_state, policy_context, dynamic_context, pre_routes, required_piece_ids = _build_event_pre_routes(
        dynamic_state,
        event,
        context,
        config,
    )

    severity = _infer_event_severity(event)
    replanned_solution = run_real_time_alns(
        context=context,
        config=config,
        policy_context=policy_context,
        dynamic_context=dynamic_context,
        initial_routes=pre_routes,
        required_piece_ids=required_piece_ids,
        baseline_solution=dynamic_state.active_solution,
        locked_task_ids=dynamic_state.frozen_task_ids,
        severity=severity,
    )
    new_state = build_dynamic_state(replanned_solution, context, event.event_time_min)
    new_state.frozen_task_ids = compute_frozen_task_ids(new_state, dynamic_context.freeze_horizon_min)
    new_state.event_log = previous_event_log + [event]
    return new_state
