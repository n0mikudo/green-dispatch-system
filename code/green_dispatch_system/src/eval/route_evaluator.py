from __future__ import annotations

from typing import Iterable

from src.core.enums import EnergyType, GreenMode
from src.core.models import (
    CostBreakdown,
    DynamicContext,
    EvalContext,
    PolicyContext,
    RouteDraft,
    RoutePlan,
    RouteStop,
)
from .energy_cost import accumulate_arc_costs
from .time_window import evaluate_time_window
from .travel_time import travel


def _task_node(task_id: str, context: EvalContext) -> int:
    return int(context.tasks[task_id].customer_id)


def evaluate_route(
    route_draft: RouteDraft,
    context: EvalContext,
    policy_context: PolicyContext | None = None,
    dynamic_context: DynamicContext | None = None,
) -> RoutePlan:
    vehicle = context.vehicles[route_draft.vehicle_type_id]
    task_sequence = list(route_draft.task_sequence)
    breakdown = CostBreakdown()
    violation_codes: list[str] = []
    stops: list[RouteStop] = []

    if not task_sequence:
        return RoutePlan(
            route_id=route_draft.route_id,
            vehicle_type_id=route_draft.vehicle_type_id,
            departure_min=route_draft.departure_min,
            return_min=float(route_draft.departure_min),
            task_sequence=[],
            stops=[],
            cost_breakdown=breakdown,
            feasible=True,
            violation_codes=[],
        )

    total_weight = sum(context.tasks[task_id].weight for task_id in task_sequence)
    total_volume = sum(context.tasks[task_id].volume for task_id in task_sequence)
    if total_weight > vehicle.capacity_weight + 1e-9:
        violation_codes.append("OVER_WEIGHT")
    if total_volume > vehicle.capacity_volume + 1e-9:
        violation_codes.append("OVER_VOLUME")

    breakdown.fixed_cost = vehicle.fixed_cost
    current_time = float(route_draft.departure_min)
    current_node = 0
    load_weight = total_weight
    load_volume = total_volume

    for task_id in task_sequence:
        task = context.tasks[task_id]
        travel_result = travel(
            context.distance_matrix,
            current_node,
            _task_node(task_id, context),
            current_time,
            context.speed_calendar,
        )
        accumulate_arc_costs(
            breakdown,
            travel_result,
            vehicle,
            load_weight,
            context.cost_params,
        )
        arrival_min = travel_result.arrival_min
        tw_eval = evaluate_time_window(
            arrival_min=arrival_min,
            tw_start_min=task.tw_start_min,
            tw_end_min=task.tw_end_min,
            service_min=task.service_min,
            wait_cost_per_hour=context.cost_params["wait_cost_per_hour"],
            late_cost_per_hour=context.cost_params["late_cost_per_hour"],
        )
        breakdown.wait_cost += tw_eval["wait_cost"]
        breakdown.late_cost += tw_eval["late_cost"]

        if policy_context and policy_context.enabled:
            is_green = task.customer_id in context.top30_green_customers if policy_context.green_mode == GreenMode.NEAREST_30 else task.is_green
            if vehicle.energy_type == EnergyType.FUEL and is_green and arrival_min < policy_context.fuel_forbid_before_min:
                violation_codes.append("POLICY_GREEN_FUEL_BEFORE_16")

        stops.append(
            RouteStop(
                task_id=task_id,
                customer_id=task.customer_id,
                arrival_min=arrival_min,
                service_start_min=tw_eval["service_start_min"],
                depart_min=tw_eval["depart_min"],
                wait_min=tw_eval["wait_min"],
                late_min=tw_eval["late_min"],
                load_before_weight=load_weight,
                load_after_weight=load_weight - task.weight,
                load_before_volume=load_volume,
                load_after_volume=load_volume - task.volume,
            )
        )
        load_weight -= task.weight
        load_volume -= task.volume
        current_time = tw_eval["depart_min"]
        current_node = task.customer_id

    return_travel = travel(
        context.distance_matrix,
        current_node,
        0,
        current_time,
        context.speed_calendar,
    )
    accumulate_arc_costs(
        breakdown,
        return_travel,
        vehicle,
        load_weight,
        context.cost_params,
    )
    breakdown.refresh_total()

    return RoutePlan(
        route_id=route_draft.route_id,
        vehicle_type_id=route_draft.vehicle_type_id,
        departure_min=route_draft.departure_min,
        return_min=return_travel.arrival_min,
        task_sequence=task_sequence,
        stops=stops,
        cost_breakdown=breakdown,
        feasible=not violation_codes,
        violation_codes=violation_codes,
    )


def iter_piece_ids_for_route(route_draft: RouteDraft, context: EvalContext) -> Iterable[str]:
    for task_id in route_draft.task_sequence:
        for piece_id in context.tasks[task_id].piece_ids:
            yield piece_id

