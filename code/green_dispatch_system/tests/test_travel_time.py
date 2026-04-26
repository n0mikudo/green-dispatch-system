from src.core.enums import TailSpeedMode
from src.eval.speed_profile import build_speed_calendar
from src.eval.travel_time import travel


def test_piecewise_travel_time_across_periods():
    calendar = build_speed_calendar(TailSpeedMode.REALISTIC_EVENING)
    distance_matrix = {
        0: {0: 0.0, 1: 20.0},
        1: {0: 20.0, 1: 0.0},
    }
    result = travel(distance_matrix, 0, 1, 55.0, calendar)
    assert result.arrival_min > 55.0
    assert result.total_distance_km == 20.0
    assert len(result.segments) >= 2
