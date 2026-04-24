from __future__ import annotations


def minute_to_clock(minute_value: float) -> str:
    total = int(round(minute_value))
    hour = 8 + total // 60
    minute = total % 60
    return f"{hour:02d}:{minute:02d}"


def clock_to_minute(clock_text: str) -> int:
    hour, minute = map(int, clock_text.split(":"))
    return (hour - 8) * 60 + minute

