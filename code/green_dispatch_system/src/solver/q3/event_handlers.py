from __future__ import annotations

import math

from src.core.enums import PieceStatus, TaskStatus
from src.core.models import Customer, ShipmentPiece, Task


def _recompute_top30(context) -> None:
    distances = []
    for customer_id, customer in context.customers.items():
        distances.append((customer_id, math.hypot(customer.x, customer.y)))
    distances.sort(key=lambda item: item[1])
    context.top30_green_customers = {customer_id for customer_id, _dist in distances[:30]}


def _refresh_task_from_piece_ids(context, task_id: str, piece_ids: list[str]) -> None:
    task = context.tasks[task_id]
    if not piece_ids:
        del context.tasks[task_id]
        return
    context.tasks[task_id] = Task(
        task_id=task.task_id,
        customer_id=task.customer_id,
        piece_ids=tuple(piece_ids),
        weight=sum(context.pieces[piece_id].weight for piece_id in piece_ids),
        volume=sum(context.pieces[piece_id].volume for piece_id in piece_ids),
        tw_start_min=task.tw_start_min,
        tw_end_min=task.tw_end_min,
        service_min=task.service_min,
        is_green=task.is_green,
        source=task.source,
    )


def handle_cancel_order(event, context, dynamic_state) -> None:
    raw_order_ids = set(event.payload["raw_order_ids"])
    affected_piece_ids = [piece_id for piece_id, piece in context.pieces.items() if piece.raw_order_id in raw_order_ids]
    affected_task_ids = {
        task_id
        for task_id, task in context.tasks.items()
        if any(piece_id in affected_piece_ids for piece_id in task.piece_ids)
    }
    for task_id in affected_task_ids:
        remaining_piece_ids = [piece_id for piece_id in context.tasks[task_id].piece_ids if piece_id not in affected_piece_ids]
        _refresh_task_from_piece_ids(context, task_id, remaining_piece_ids)
    for piece_id in affected_piece_ids:
        dynamic_state.piece_states[piece_id] = PieceStatus.CANCELED
    for task_id in list(dynamic_state.task_states):
        if task_id not in context.tasks:
            dynamic_state.task_states[task_id] = TaskStatus.REMOVED


def handle_add_order(event, context, dynamic_state) -> None:
    payload = event.payload
    customer_id = int(payload["customer_id"])
    if customer_id not in context.customers:
        raise ValueError("Dynamic add_order for unseen customer requires prior customer master entry.")
    next_raw_order_id = max(piece.raw_order_id for piece in context.pieces.values()) + 1
    weight = float(payload["weight"])
    volume = float(payload["volume"])
    piece_count = max(math.ceil(weight / 3000.0), math.ceil(volume / 15.0), 1)
    new_piece_ids = []
    for piece_index in range(1, piece_count + 1):
        piece_id = f"O{next_raw_order_id}_P{piece_index:02d}"
        context.pieces[piece_id] = ShipmentPiece(
            piece_id=piece_id,
            raw_order_id=next_raw_order_id,
            customer_id=customer_id,
            piece_index=piece_index,
            piece_count=piece_count,
            weight=weight / piece_count,
            volume=volume / piece_count,
            oversize_split=piece_count > 1,
        )
        new_piece_ids.append(piece_id)

    existing_merge_task = None
    for task in context.tasks.values():
        if (
            task.customer_id == customer_id
            and task.tw_start_min == int(payload["tw_start_min"])
            and task.tw_end_min == int(payload["tw_end_min"])
            and dynamic_state.task_states.get(task.task_id) == TaskStatus.ADJUSTABLE
        ):
            existing_merge_task = task.task_id
            break

    if existing_merge_task is not None:
        merged_piece_ids = list(context.tasks[existing_merge_task].piece_ids) + new_piece_ids
        _refresh_task_from_piece_ids(context, existing_merge_task, merged_piece_ids)
    else:
        next_task_num = sum(1 for task in context.tasks.values() if task.customer_id == customer_id) + 1
        customer = context.customers[customer_id]
        task_id = f"C{customer_id:03d}_D{next_task_num:02d}"
        context.tasks[task_id] = Task(
            task_id=task_id,
            customer_id=customer_id,
            piece_ids=tuple(new_piece_ids),
            weight=weight,
            volume=volume,
            tw_start_min=int(payload["tw_start_min"]),
            tw_end_min=int(payload["tw_end_min"]),
            service_min=20,
            is_green=customer.is_green_strict,
            source="dynamic_add",
        )
        dynamic_state.task_states[task_id] = TaskStatus.ADJUSTABLE


def handle_change_address(event, context, dynamic_state) -> None:
    payload = event.payload
    task_id = payload["task_id"]
    if task_id == "AUTO_SELECT_LATEST_ROUTE_TASK":
        adjustable = [
            task_id
            for task_id, status in dynamic_state.task_states.items()
            if status == TaskStatus.ADJUSTABLE
        ]
        if not adjustable:
            return
        task_id = sorted(adjustable)[-1]
    task = context.tasks[task_id]
    new_x = float(payload["new_x"])
    new_y = float(payload["new_y"])
    new_customer_id = max(context.node_coords) + 1

    for node_id, (x, y) in list(context.node_coords.items()):
        euclidean = math.hypot(new_x - x, new_y - y)
        road_distance = euclidean * context.road_distance_ratio
        context.distance_matrix.setdefault(new_customer_id, {})
        context.distance_matrix[new_customer_id][node_id] = road_distance
        context.distance_matrix.setdefault(node_id, {})
        context.distance_matrix[node_id][new_customer_id] = road_distance
    context.distance_matrix[new_customer_id][new_customer_id] = 0.0
    context.node_coords[new_customer_id] = (new_x, new_y)

    is_green = math.hypot(new_x, new_y) <= 10.0 + 1e-9
    context.customers[new_customer_id] = Customer(
        customer_id=new_customer_id,
        x=new_x,
        y=new_y,
        tw_start_min=task.tw_start_min,
        tw_end_min=task.tw_end_min,
        is_green_strict=is_green,
        is_green_top30=False,
        has_order=True,
    )
    _recompute_top30(context)
    context.tasks[task_id] = Task(
        task_id=task.task_id,
        customer_id=new_customer_id,
        piece_ids=task.piece_ids,
        weight=task.weight,
        volume=task.volume,
        tw_start_min=task.tw_start_min,
        tw_end_min=task.tw_end_min,
        service_min=task.service_min,
        is_green=is_green,
        source="address_changed",
    )


def handle_change_time_window(event, context, dynamic_state) -> None:
    payload = event.payload
    task_id = payload["task_id"]
    if task_id == "AUTO_SELECT_LATEST_ROUTE_TASK":
        adjustable = [
            task_id
            for task_id, status in dynamic_state.task_states.items()
            if status == TaskStatus.ADJUSTABLE
        ]
        if not adjustable:
            return
        task_id = sorted(adjustable)[-1]
    task = context.tasks[task_id]
    context.tasks[task_id] = Task(
        task_id=task.task_id,
        customer_id=task.customer_id,
        piece_ids=task.piece_ids,
        weight=task.weight,
        volume=task.volume,
        tw_start_min=int(payload["new_tw_start_min"]),
        tw_end_min=int(payload["new_tw_end_min"]),
        service_min=task.service_min,
        is_green=task.is_green,
        source="time_window_changed",
    )
