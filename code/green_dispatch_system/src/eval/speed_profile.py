from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.core.enums import TailSpeedMode
from src.core.models import SpeedCalendar, SpeedPeriod


def build_speed_calendar(tail_mode: TailSpeedMode) -> SpeedCalendar:
    if tail_mode == TailSpeedMode.REALISTIC_EVENING:
        periods = [
            SpeedPeriod(0, 60, 9.8, 4.7),       # 08:00-09:00 congestion
            SpeedPeriod(60, 120, 55.3, 0.1),    # 09:00-10:00 smooth
            SpeedPeriod(120, 210, 35.4, 5.2),   # 10:00-11:30 normal
            SpeedPeriod(210, 300, 9.8, 4.7),    # 11:30-13:00 congestion
            SpeedPeriod(300, 420, 55.3, 0.1),   # 13:00-15:00 smooth
            SpeedPeriod(420, 540, 35.4, 5.2),   # 15:00-17:00 normal
            SpeedPeriod(540, 660, 9.8, 4.7),    # 17:00-19:00 congestion
            SpeedPeriod(660, 750, 35.4, 5.2),   # 19:00-20:30 normal
            SpeedPeriod(750, 1380, 55.3, 0.1),  # 20:30-07:00 smooth
            SpeedPeriod(1380, 1440, 35.4, 5.2), # 07:00-08:00 normal
        ]
    else:
        if tail_mode == TailSpeedMode.NORMAL_AFTER_17:
            tail_mean, tail_std = 35.4, 5.2
        elif tail_mode == TailSpeedMode.SMOOTH_AFTER_17:
            tail_mean, tail_std = 55.3, 0.1
        else:
            tail_mean, tail_std = 9.8, 4.7

        periods = [
            SpeedPeriod(0, 60, 9.8, 4.7),
            SpeedPeriod(60, 120, 55.3, 0.1),
            SpeedPeriod(120, 210, 35.4, 5.2),
            SpeedPeriod(210, 300, 9.8, 4.7),
            SpeedPeriod(300, 420, 55.3, 0.1),
            SpeedPeriod(420, 540, 35.4, 5.2),
            SpeedPeriod(540, 1440, tail_mean, tail_std),
        ]
    return SpeedCalendar(periods=periods, tail_mode=tail_mode)


def _sample_truncated_normal(mean: float, std: float, rng: np.random.Generator) -> float:
    while True:
        sampled = float(rng.normal(mean, std))
        if sampled > 0.1:
            return sampled


def sample_speed_calendar(base_calendar: SpeedCalendar, seed: int | None = None) -> SpeedCalendar:
    rng = np.random.default_rng(seed)
    sampled_periods = [
        replace(period, mean_speed_kmph=_sample_truncated_normal(period.mean_speed_kmph, period.std_speed_kmph, rng))
        for period in base_calendar.periods
    ]
    return SpeedCalendar(periods=sampled_periods, tail_mode=base_calendar.tail_mode)
