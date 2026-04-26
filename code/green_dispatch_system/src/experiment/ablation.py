from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.core.config import resolve_project_path
from src.core.utils import seed_everything
from src.data.loaders import load_eval_context
from src.solver.q1.alns_q1 import solve_q1
from src.solver.q2.policy_rules import build_policy_context


def _scenario_config(config: dict[str, Any], seed_offset: int) -> dict[str, Any]:
    scenario = copy.deepcopy(config)
    scenario["project"]["seed"] = int(config["project"]["seed"]) + seed_offset
    seed_everything(int(scenario["project"]["seed"]))
    scenario_iterations = int(config["experiment"].get("scenario_alns_iterations", config["solver"]["alns_iterations"]))
    scenario["solver"]["alns_iterations"] = min(int(config["solver"]["alns_iterations"]), scenario_iterations)
    return scenario


def _run_ablation_case(config: dict[str, Any], name: str, seed_offset: int, overrides: dict[str, Any]) -> dict[str, Any]:
    scenario = _scenario_config(config, seed_offset)
    for section, values in overrides.items():
        scenario.setdefault(section, {})
        scenario[section].update(values)
    started = time.perf_counter()
    processed_dir = resolve_project_path(scenario, scenario["data"]["processed_dir"])
    context = load_eval_context(processed_dir, scenario)
    policy_context = build_policy_context(scenario) if bool(scenario["policy"]["enabled"]) else None
    solution = solve_q1(context, scenario, policy_context=policy_context, solution_id=f"ablation_{name}")
    feasible = not solution.meta.get("route_violation_codes", {}) and not solution.meta.get("fleet_violations", {})
    return {
        "experiment_name": name,
        "total_cost": solution.total_cost,
        "total_emission": solution.total_emission,
        "route_count": len(solution.routes),
        "feasible": feasible,
        "runtime_sec": round(time.perf_counter() - started, 3),
        "violation_summary": json.dumps(
            {
                "fleet_violations": solution.meta.get("fleet_violations", {}),
                "route_violation_codes": solution.meta.get("route_violation_codes", {}),
                "assignment_failed": solution.meta.get("assignment_failed", False),
            },
            ensure_ascii=False,
        ),
    }


def run_ablation(config: dict, output_dir: str | Path) -> dict:
    output_path = Path(output_dir)
    cases = [
        ("main_method", 0, {}),
        ("no_runtime_refinement", 1, {"data": {"runtime_refinement_enabled": False}}),
        ("greedy_fleet_assignment", 2, {"solver": {"fleet_assignment_mode": "greedy"}}),
        ("no_local_search", 3, {"solver": {"enable_local_search": False}}),
        ("no_exact_repair", 4, {"solver": {"enable_exact_repair": False}}),
        ("no_targeted_repair", 5, {"policy": {"targeted_repair_enabled": False, "enabled": True}}),
        (
            "no_stability_penalty",
            6,
            {"dynamic": {"stability_weight": 0.0, "eta_change_weight": 0.0, "new_vehicle_weight": 0.0}},
        ),
    ]
    rows = [_run_ablation_case(config, name, seed_offset, overrides) for name, seed_offset, overrides in cases]
    main_cost = next((row["total_cost"] for row in rows if row["experiment_name"] == "main_method"), None)
    for row in rows:
        row["delta_cost_pct"] = (
            (row["total_cost"] - main_cost) / main_cost if main_cost and row["total_cost"] < float("inf") else None
        )
    result = {"experiments": rows}
    (output_path / "ablation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(output_path / "ablation_detailed.csv", index=False, encoding="utf-8-sig")
    return result

