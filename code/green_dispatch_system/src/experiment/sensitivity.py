from __future__ import annotations

import copy
import json
from pathlib import Path

from src.core.config import resolve_project_path
from src.data.loaders import load_eval_context
from src.solver.q1.alns_q1 import solve_q1
from src.solver.q2.policy_rules import build_policy_context


def run_sensitivity(config: dict, output_dir: str | Path) -> dict:
    processed_dir = resolve_project_path(config, config["data"]["processed_dir"])
    scenarios = []
    for green_mode in ["strict_radius_10", "nearest_30"]:
        scenario_config = copy.deepcopy(config)
        scenario_config["policy"]["green_mode"] = green_mode
        context = load_eval_context(processed_dir, scenario_config)
        policy_context = build_policy_context(scenario_config) if bool(scenario_config["policy"]["enabled"]) else None
        solution = solve_q1(context, scenario_config, policy_context=policy_context, solution_id=f"sensitivity_{green_mode}")
        scenarios.append(
            {
                "green_mode": green_mode,
                "total_cost": solution.total_cost,
                "total_emission": solution.total_emission,
                "route_count": len(solution.routes),
            }
        )
    result = {"scenarios": scenarios}
    target = Path(output_dir) / "sensitivity.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result

