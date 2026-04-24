from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from src.core.config import resolve_project_path
from src.core.models import RouteDraft
from src.data.loaders import load_eval_context
from src.eval.feasibility import evaluate_solution
from src.eval.speed_profile import sample_speed_calendar
from src.io.export_tables import load_solution_from_json
from src.solver.q1.alns_q1 import solve_q1
from src.solver.q2.policy_rules import build_policy_context


def run_robustness(config: dict, output_dir: str | Path) -> dict:
    processed_dir = resolve_project_path(config, config["data"]["processed_dir"])
    context = load_eval_context(processed_dir, config)
    policy_context = build_policy_context(config) if bool(config["policy"]["enabled"]) else None
    q1_output = resolve_project_path(config, f"{config['project']['output_dir']}/q1/best_solution.json")
    if q1_output.exists():
        solution = load_solution_from_json(q1_output)
    else:
        solution = solve_q1(context, config, policy_context=policy_context, solution_id="robustness_q1")
    route_drafts = [
        RouteDraft(
            route_id=route.route_id,
            vehicle_type_id=route.vehicle_type_id,
            departure_min=int(route.departure_min),
            task_sequence=list(route.task_sequence),
        )
        for route in solution.routes
    ]
    costs = []
    emissions = []
    late_totals = []
    samples = int(config["experiment"]["monte_carlo_samples"])
    for sample_idx in range(samples):
        sample_context = copy.deepcopy(context)
        sample_context.speed_calendar = sample_speed_calendar(context.speed_calendar, seed=sample_idx + int(config["project"]["seed"]))
        evaluated = evaluate_solution(route_drafts, sample_context, f"robust_{sample_idx}", solution.problem, policy_context=policy_context)
        costs.append(evaluated.total_cost)
        emissions.append(evaluated.total_emission)
        late_totals.append(sum(stop.late_min for route in evaluated.routes for stop in route.stops))
    result = {
        "mean_cost": float(np.mean(costs)),
        "std_cost": float(np.std(costs)),
        "p95_cost": float(np.percentile(costs, 95)),
        "mean_emission": float(np.mean(emissions)),
        "late_probability": float(np.mean(np.array(late_totals) > 0)),
        "cvar95_cost": float(np.mean(sorted(costs)[max(0, int(0.95 * len(costs)) - 1) :])),
    }
    target = Path(output_dir) / "robustness.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
