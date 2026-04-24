from __future__ import annotations

from src.core.models import SpeedCalendar, TravelResult, TravelSegment


def get_speed_at(calendar: SpeedCalendar, minute_value: float) -> tuple[int, int, float]:
    day_minute = minute_value % 1440.0
    for period in calendar.periods:
        if period.start_min <= day_minute < period.end_min:
            offset = minute_value - day_minute
            return (
                int(period.start_min + offset),
                int(period.end_min + offset),
                period.mean_speed_kmph,
            )
    tail = calendar.periods[-1]
    offset = minute_value - day_minute
    return int(tail.start_min + offset), int(tail.end_min + offset), tail.mean_speed_kmph


def travel(
    distance_matrix: dict[int, dict[int, float]],
    from_node: int,
    to_node: int,
    depart_min: float,
    calendar: SpeedCalendar,
) -> TravelResult:
    total_distance_km = float(distance_matrix[from_node][to_node])
    if from_node == to_node:
        return TravelResult(
            arrival_min=depart_min,
            total_travel_min=0.0,
            total_distance_km=0.0,
            segments=tuple(),
        )

    remaining_distance = total_distance_km
    current_time = float(depart_min)
    segments: list[TravelSegment] = []

    while remaining_distance > 1e-9:
        period_start, period_end, speed = get_speed_at(calendar, current_time)
        available_min = period_end - current_time
        distance_possible = speed * available_min / 60.0
        if distance_possible >= remaining_distance:
            duration_min = remaining_distance / speed * 60.0
            segments.append(
                TravelSegment(
                    period_start_min=period_start,
                    period_end_min=current_time + duration_min,
                    speed_kmph=speed,
                    distance_km=remaining_distance,
                    duration_min=duration_min,
                )
            )
            current_time += duration_min
            remaining_distance = 0.0
        else:
            segments.append(
                TravelSegment(
                    period_start_min=period_start,
                    period_end_min=period_end,
                    speed_kmph=speed,
                    distance_km=distance_possible,
                    duration_min=available_min,
                )
            )
            current_time = float(period_end)
            remaining_distance -= distance_possible

    return TravelResult(
        arrival_min=current_time,
        total_travel_min=current_time - depart_min,
        total_distance_km=total_distance_km,
        segments=tuple(segments),
    )
