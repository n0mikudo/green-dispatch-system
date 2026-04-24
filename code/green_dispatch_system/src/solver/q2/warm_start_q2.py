from __future__ import annotations

from src.core.models import RouteDraft, StaticSolution


def solution_to_route_drafts(solution: StaticSolution) -> list[RouteDraft]:
    return [
        RouteDraft(
            route_id=route.route_id,
            vehicle_type_id=route.vehicle_type_id,
            departure_min=int(route.departure_min),
            task_sequence=list(route.task_sequence),
        )
        for route in solution.routes
    ]

