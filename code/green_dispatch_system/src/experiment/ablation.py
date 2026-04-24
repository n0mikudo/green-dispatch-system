from __future__ import annotations

import copy
import json
from pathlib import Path

from src.core.config import resolve_project_path
from src.data.loaders import load_eval_context
from src.solver.q1.alns_q1 import solve_q1
from src.solver.q2.policy_rules import build_policy_context


def run_ablation(config: dict, output_dir: str | Path) -> dict:
    processed_dir = resolve_project_path(config, config["data"]["processed_dir"])
    experiments = []
    for departure_grid in [5, 15]:
        scenario = copy.deepcopy(config)
        scenario["solver"]["departure_grid_min"] = departure_grid
        context = load_eval_context(processed_dir, scenario)
        policy_context = build_policy_context(scenario) if bool(scenario["policy"]["enabled"]) else None
        solution = solve_q1(context, scenario, policy_context=policy_context, solution_id=f"ablation_dep_{departure_grid}")
        experiments.append(
            {
                "departure_grid_min": departure_grid,
                "total_cost": solution.total_cost,
                "total_emission": solution.total_emission,
            }
        )
    result = {"experiments": experiments}
    target = Path(output_dir) / "ablation.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result

