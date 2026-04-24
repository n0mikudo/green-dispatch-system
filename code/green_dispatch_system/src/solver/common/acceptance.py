from __future__ import annotations

import math
import random


def accept_solution(current_objective: float, candidate_objective: float, temperature: float) -> bool:
    if candidate_objective <= current_objective:
        return True
    if temperature <= 1e-9:
        return False
    probability = math.exp(-(candidate_objective - current_objective) / temperature)
    return random.random() < probability

