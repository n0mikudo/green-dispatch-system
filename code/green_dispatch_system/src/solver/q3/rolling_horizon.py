from __future__ import annotations

from collections import Counter

from src.core.enums import EventType, TaskStatus
from src.core.models import DynamicContext, DynamicState, PolicyContext, RouteDraft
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
    if event.event_type in {EventType.CANCEL_ORDER}:
        count = len(event.payload.get("raw_order_ids", []))
        return "low" if count <= 3 else "mid"
    if event.event_type in {EventType.ADD_ORDER, EventType.CHANGE_TIME_WINDOW, EventType.CHANGE_ADDRESS}:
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


def replan_after_event(
    dynamic_state: DynamicState,
    event,
    context,
    config: dict,
) -> DynamicState:
    policy_context = build_policy_context(config)
    dynamic_context = DynamicContext(
        enabled=bool(config["dynamic"]["enabled"]),
        freeze_horizon_min=int(config["dynamic"]["freeze_horizon_min"]),
        committed_eta_threshold_min=int(config["dynamic"]["committed_eta_threshold_min"]),
        stability_weight=float(config["dynamic"]["stability_weight"]),
        eta_change_weight=float(config["dynamic"]["eta_change_weight"]),
        new_vehicle_weight=float(config["dynamic"]["new_vehicle_weight"]),
    )

    previous_event_log = list(dynamic_state.event_log)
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

    # Only tasks newly created by the event are added as temporary singleton routes.
    for task_id in sorted(dynamic_only_task_ids):
        if task_id not in context.tasks:
            continue
        pre_routes.append(
            RouteDraft(
                route_id=f"TMP_{task_id}",
                vehicle_type_id="F3000",
                departure_min=max(event.event_time_min, 0),
                task_sequence=[task_id],
            )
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
