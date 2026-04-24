from __future__ import annotations

import random


def weighted_choice(weight_map: dict[str, float]) -> str:
    items = list(weight_map.items())
    total_weight = sum(weight for _name, weight in items)
    target = random.random() * total_weight
    cumulative = 0.0
    for name, weight in items:
        cumulative += weight
        if cumulative >= target:
            return name
    return items[-1][0]

