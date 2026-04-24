from __future__ import annotations


def evaluate_time_window(
    arrival_min: float,
    tw_start_min: int,
    tw_end_min: int,
    service_min: int,
    wait_cost_per_hour: float,
    late_cost_per_hour: float,
) -> dict[str, float]:
    wait_min = max(0.0, float(tw_start_min) - float(arrival_min))
    late_min = max(0.0, float(arrival_min) - float(tw_end_min))
    service_start_min = max(float(arrival_min), float(tw_start_min))
    depart_min = service_start_min + float(service_min)
    return {
        "wait_min": wait_min,
        "late_min": late_min,
        "service_start_min": service_start_min,
        "depart_min": depart_min,
        "wait_cost": wait_cost_per_hour * wait_min / 60.0,
        "late_cost": late_cost_per_hour * late_min / 60.0,
    }

