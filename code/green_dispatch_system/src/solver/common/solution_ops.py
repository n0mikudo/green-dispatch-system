from __future__ import annotations

import copy
from collections import defaultdict

from src.core.models import EvalContext, RouteDraft, Task


def clone_routes(routes: list[RouteDraft]) -> list[RouteDraft]:
    return [route.clone() for route in routes]


def compact_routes(routes: list[RouteDraft]) -> list[RouteDraft]:
    return [route for route in routes if route.task_sequence]


def all_task_ids(routes: list[RouteDraft]) -> list[str]:
    task_ids: list[str] = []
    for route in routes:
        task_ids.extend(route.task_sequence)
    return task_ids


def next_route_id(routes: list[RouteDraft], prefix: str = "R") -> str:
    max_id = 0
    for route in routes:
        digits = "".join(ch for ch in route.route_id if ch.isdigit())
        if digits:
            max_id = max(max_id, int(digits))
    return f"{prefix}{max_id + 1:04d}"


def remove_task_ids(routes: list[RouteDraft], task_ids_to_remove: set[str]) -> tuple[list[RouteDraft], list[str]]:
    removed: list[str] = []
    new_routes = clone_routes(routes)
    for route in new_routes:
        kept = []
        for task_id in route.task_sequence:
            if task_id in task_ids_to_remove:
                removed.append(task_id)
            else:
                kept.append(task_id)
        route.task_sequence = kept
    return compact_routes(new_routes), removed


def insert_task_copy(routes: list[RouteDraft], route_index: int, position: int, task_id: str) -> list[RouteDraft]:
    candidate = clone_routes(routes)
    candidate[route_index].task_sequence.insert(position, task_id)
    return candidate


def append_new_route(
    routes: list[RouteDraft],
    vehicle_type_id: str,
    departure_min: int,
    task_ids: list[str],
) -> list[RouteDraft]:
    candidate = clone_routes(routes)
    candidate.append(
        RouteDraft(
            route_id=next_route_id(candidate),
            vehicle_type_id=vehicle_type_id,
            departure_min=departure_min,
            task_sequence=list(task_ids),
        )
    )
    return candidate


def customer_task_groups(task_ids: list[str], context: EvalContext) -> dict[int, list[str]]:
    groups: dict[int, list[str]] = defaultdict(list)
    for task_id in task_ids:
        groups[context.tasks[task_id].customer_id].append(task_id)
    return groups


def register_split_tasks(
    context: EvalContext,
    task_id: str,
    split_piece_groups: list[list[str]],
) -> list[str]:
    source_task = context.tasks[task_id]
    new_ids: list[str] = []
    for split_idx, piece_group in enumerate(split_piece_groups, start=1):
        weight = sum(context.pieces[piece_id].weight for piece_id in piece_group)
        volume = sum(context.pieces[piece_id].volume for piece_id in piece_group)
        new_task_id = f"{task_id}#S{split_idx}"
        context.tasks[new_task_id] = Task(
            task_id=new_task_id,
            customer_id=source_task.customer_id,
            piece_ids=tuple(piece_group),
            weight=weight,
            volume=volume,
            tw_start_min=source_task.tw_start_min,
            tw_end_min=source_task.tw_end_min,
            service_min=source_task.service_min,
            is_green=source_task.is_green,
            source="split",
        )
        new_ids.append(new_task_id)
    return new_ids


def deepcopy_context(context: EvalContext) -> EvalContext:
    return copy.deepcopy(context)

