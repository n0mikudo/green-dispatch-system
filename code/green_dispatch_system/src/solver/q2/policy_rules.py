from __future__ import annotations

from src.core.enums import GreenMode
from src.core.models import PolicyContext, RoutePlan


def build_policy_context(config: dict) -> PolicyContext:
    return PolicyContext(
        enabled=bool(config["policy"]["enabled"]),
        green_mode=GreenMode(config["policy"]["green_mode"]),
        fuel_forbid_before_min=int(config["policy"]["fuel_forbid_before_min"]),
        use_arc_crossing_sensitivity=bool(config["policy"]["use_arc_crossing_sensitivity"]),
    )


def find_policy_violating_tasks(solution, _context, _policy_context: PolicyContext) -> list[str]:
    violating: list[str] = []
    for route in solution.routes:
        if "POLICY_GREEN_FUEL_BEFORE_16" in route.violation_codes:
            violating.extend(
                stop.task_id
                for stop in route.stops
                if stop.arrival_min < _policy_context.fuel_forbid_before_min
            )
    return sorted(set(violating))


def route_policy_feasible(route: RoutePlan) -> bool:
    return "POLICY_GREEN_FUEL_BEFORE_16" not in route.violation_codes

