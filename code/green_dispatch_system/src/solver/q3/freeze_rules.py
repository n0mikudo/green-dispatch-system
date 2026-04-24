from __future__ import annotations

from src.core.enums import TaskStatus


def compute_frozen_task_ids(dynamic_state, freeze_horizon_min: int) -> set[str]:
    frozen = {
        task_id
        for task_id, status in dynamic_state.task_states.items()
        if status in {TaskStatus.COMPLETED, TaskStatus.IN_SERVICE, TaskStatus.COMMITTED}
    }
    for route in dynamic_state.active_solution.routes:
        for stop in route.stops:
            if stop.task_id in frozen:
                continue
            if 0 <= stop.service_start_min - dynamic_state.current_time_min <= freeze_horizon_min:
                frozen.add(stop.task_id)
    return frozen

