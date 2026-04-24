from __future__ import annotations

import json
from pathlib import Path

from src.core.enums import EventType
from src.core.models import Event


def load_events(path: str | Path) -> list[Event]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    events = [
        Event(
            event_id=str(item["event_id"]),
            event_type=EventType(item["event_type"]),
            event_time_min=int(item["event_time_min"]),
            payload={key: value for key, value in item.items() if key not in {"event_id", "event_type", "event_time_min"}},
        )
        for item in payload
    ]
    events.sort(key=lambda event: event.event_time_min)
    return events

