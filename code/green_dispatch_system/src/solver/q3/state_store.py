from __future__ import annotations

from collections import defaultdict

from src.core.enums import PieceStatus, TaskStatus
from src.core.models import DynamicState, StaticSolution, VehicleRuntimeState


def build_dynamic_state(solution: StaticSolution, context, current_time_min: int) -> DynamicState:
    piece_states = {piece_id: PieceStatus.UNASSIGNED for piece_id in context.pieces}
    task_states = {task_id: TaskStatus.REMOVED for task_id in context.tasks}
    vehicle_states: dict[str, VehicleRuntimeState] = {}

    for route in solution.routes:
        remaining_route_task_ids = []
        onboard_piece_ids: list[str] = []
        current_node_id = 0
        current_arc = None
        committed_next_task_id = None
        completed_task_ids: set[str] = set()

        if current_time_min < route.departure_min:
            remaining_route_task_ids = list(route.task_sequence)
            onboard_piece_ids = []
            current_node_id = 0
        else:
            previous_depart = route.departure_min
            previous_node = 0
            for stop in route.stops:
                task = context.tasks[stop.task_id]
                if stop.depart_min <= current_time_min:
                    task_states[stop.task_id] = TaskStatus.COMPLETED
                    completed_task_ids.add(stop.task_id)
                    for piece_id in task.piece_ids:
                        piece_states[piece_id] = PieceStatus.DELIVERED
                    current_node_id = task.customer_id
                    previous_depart = stop.depart_min
                    previous_node = task.customer_id
                elif stop.arrival_min <= current_time_min < stop.depart_min:
                    task_states[stop.task_id] = TaskStatus.IN_SERVICE
                    committed_next_task_id = stop.task_id
                    current_node_id = task.customer_id
                    remaining_route_task_ids.append(stop.task_id)
                    for piece_id in task.piece_ids:
                        piece_states[piece_id] = PieceStatus.ONBOARD_NOT_DELIVERED
                    previous_depart = current_time_min
                    previous_node = task.customer_id
                else:
                    if previous_depart <= current_time_min < stop.arrival_min and committed_next_task_id is None:
                        committed_next_task_id = stop.task_id
                        current_arc = (previous_node, task.customer_id)
                        task_states[stop.task_id] = TaskStatus.COMMITTED
                    elif task_states.get(stop.task_id) != TaskStatus.COMMITTED:
                        task_states[stop.task_id] = TaskStatus.ADJUSTABLE
                    remaining_route_task_ids.append(stop.task_id)
                    for piece_id in task.piece_ids:
                        if current_time_min >= route.departure_min:
                            piece_states[piece_id] = PieceStatus.ONBOARD_NOT_DELIVERED
                            onboard_piece_ids.append(piece_id)
                        else:
                            piece_states[piece_id] = PieceStatus.ASSIGNED_NOT_LOADED

        remaining_load_weight = sum(
            context.tasks[task_id].weight
            for task_id in route.task_sequence
            if task_id in context.tasks and task_id not in completed_task_ids
        )
        remaining_load_volume = sum(
            context.tasks[task_id].volume
            for task_id in route.task_sequence
            if task_id in context.tasks and task_id not in completed_task_ids
        )
        vehicle_states[route.route_id] = VehicleRuntimeState(
            vehicle_id=route.route_id,
            vehicle_type_id=route.vehicle_type_id,
            current_time_min=current_time_min,
            current_node_id=current_node_id,
            current_arc=current_arc,
            remaining_capacity_weight=max(0.0, context.vehicles[route.vehicle_type_id].capacity_weight - remaining_load_weight),
            remaining_capacity_volume=max(0.0, context.vehicles[route.vehicle_type_id].capacity_volume - remaining_load_volume),
            onboard_piece_ids=sorted(set(onboard_piece_ids)),
            committed_next_task_id=committed_next_task_id,
            remaining_route_task_ids=remaining_route_task_ids,
        )

    for task_id in context.tasks:
        task_states.setdefault(task_id, TaskStatus.ADJUSTABLE)
    return DynamicState(
        current_time_min=current_time_min,
        active_solution=solution,
        vehicle_states=vehicle_states,
        piece_states=piece_states,
        task_states=task_states,
        frozen_task_ids=set(),
        event_log=[],
    )
