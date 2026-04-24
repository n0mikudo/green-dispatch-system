from __future__ import annotations


def update_operator_weights(
    weights: dict[str, float],
    scores: dict[str, float],
    usage_counts: dict[str, int],
    reaction: float,
) -> dict[str, float]:
    updated = dict(weights)
    for operator_name, old_weight in weights.items():
        used = max(1, usage_counts.get(operator_name, 0))
        score = scores.get(operator_name, 0.0)
        updated[operator_name] = (1.0 - reaction) * old_weight + reaction * (score / used)
        if updated[operator_name] <= 0.0:
            updated[operator_name] = 0.1
    return updated

