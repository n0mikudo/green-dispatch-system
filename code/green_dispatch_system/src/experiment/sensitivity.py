from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.core.config import resolve_project_path
from src.core.enums import TailSpeedMode
from src.core.utils import seed_everything
from src.data.loaders import load_eval_context
from src.eval.speed_profile import build_speed_calendar
from src.solver.q1.alns_q1 import solve_q1
from src.solver.q2.policy_rules import build_policy_context


def _scenario_config(config: dict[str, Any], seed_offset: int) -> dict[str, Any]:
    scenario = copy.deepcopy(config)
    scenario["project"]["seed"] = int(config["project"]["seed"]) + seed_offset
    seed_everything(int(scenario["project"]["seed"]))
    scenario_iterations = int(config["experiment"].get("scenario_alns_iterations", config["solver"]["alns_iterations"]))
    scenario["solver"]["alns_iterations"] = min(int(config["solver"]["alns_iterations"]), scenario_iterations)
    return scenario


def _run_solution(config: dict[str, Any], solution_id: str):
    processed_dir = resolve_project_path(config, config["data"]["processed_dir"])
    context = load_eval_context(processed_dir, config)
    policy_context = build_policy_context(config) if bool(config["policy"]["enabled"]) else None
    solution = solve_q1(context, config, policy_context=policy_context, solution_id=solution_id)
    fuel_route_count = sum(count for vehicle_id, count in solution.used_vehicle_count.items() if vehicle_id.startswith("F"))
    ev_route_count = sum(count for vehicle_id, count in solution.used_vehicle_count.items() if vehicle_id.startswith("E"))
    return {
        "total_cost": solution.total_cost,
        "total_emission": solution.total_emission,
        "route_count": len(solution.routes),
        "fuel_route_count": fuel_route_count,
        "ev_route_count": ev_route_count,
        "late_cost": sum(route.cost_breakdown.late_cost for route in solution.routes),
        "feasible": not solution.meta.get("route_violation_codes", {}) and not solution.meta.get("fleet_violations", {}),
    }


def run_sensitivity(config: dict, output_dir: str | Path) -> dict:
    output_path = Path(output_dir)
    green_scope_rows = [
        {
            "green_mode": "strict_radius_10",
            "definition": "official_radius_10km_from_city_center",
            "green_customer_count": 15,
        }
    ]
    pd.DataFrame(green_scope_rows).to_csv(output_path / "green_scope_audit.csv", index=False, encoding="utf-8-sig")

    carbon_rows = []
    for idx, carbon_price in enumerate([0.0, 0.3, 0.65, 1.0, 2.0], start=10):
        scenario_config = _scenario_config(config, idx)
        scenario_config["cost"]["carbon_price_per_kg"] = carbon_price
        carbon_rows.append({"carbon_price": carbon_price, **_run_solution(scenario_config, f"sensitivity_carbon_{carbon_price}")})
    pd.DataFrame(carbon_rows).to_csv(output_path / "sensitivity_carbon_price.csv", index=False, encoding="utf-8-sig")

    ev_rows = []
    for idx, multiplier in enumerate([1.0, 1.5, 2.0], start=20):
        scenario_config = _scenario_config(config, idx)
        processed_dir = resolve_project_path(scenario_config, scenario_config["data"]["processed_dir"])
        context = load_eval_context(processed_dir, scenario_config)
        for vehicle_type in context.vehicles.values():
            if vehicle_type.type_id.startswith("E"):
                vehicle_type.fleet_size = int(round(vehicle_type.fleet_size * multiplier))
        policy_context = build_policy_context(scenario_config) if bool(scenario_config["policy"]["enabled"]) else None
        solution = solve_q1(context, scenario_config, policy_context=policy_context, solution_id=f"sensitivity_ev_{multiplier}")
        ev_rows.append(
            {
                "ev_count_multiplier": multiplier,
                "total_cost": solution.total_cost,
                "total_emission": solution.total_emission,
                "route_count": len(solution.routes),
                "ev_used": sum(count for vehicle_id, count in solution.used_vehicle_count.items() if vehicle_id.startswith("E")),
                "feasible": not solution.meta.get("route_violation_codes", {}) and not solution.meta.get("fleet_violations", {}),
            }
        )
    pd.DataFrame(ev_rows).to_csv(output_path / "sensitivity_ev_capacity.csv", index=False, encoding="utf-8-sig")

    late_rows = []
    for idx, late_cost in enumerate([50.0, 80.0, 100.0], start=30):
        scenario_config = _scenario_config(config, idx)
        scenario_config["cost"]["late_cost_per_hour"] = late_cost
        late_rows.append({"late_cost_per_hour": late_cost, **_run_solution(scenario_config, f"sensitivity_late_{late_cost}")})
    pd.DataFrame(late_rows).to_csv(output_path / "sensitivity_late_penalty.csv", index=False, encoding="utf-8-sig")

    tail_rows = []
    for idx, tail_mode in enumerate(
        [
            TailSpeedMode.REALISTIC_EVENING.value,
            TailSpeedMode.NORMAL_AFTER_17.value,
            TailSpeedMode.CONGESTED_AFTER_17.value,
            TailSpeedMode.SMOOTH_AFTER_17.value,
        ],
        start=40,
    ):
        scenario_config = _scenario_config(config, idx)
        scenario_config["time"]["speed_tail_mode"] = tail_mode
        tail_rows.append({"tail_speed_mode": tail_mode, **_run_solution(scenario_config, f"sensitivity_tail_{tail_mode}")})
    pd.DataFrame(tail_rows).to_csv(output_path / "sensitivity_tail_speed.csv", index=False, encoding="utf-8-sig")

    result = {
        "green_scope": green_scope_rows,
        "carbon_price": carbon_rows,
        "ev_capacity": ev_rows,
        "late_penalty": late_rows,
        "tail_speed": tail_rows,
    }
    (output_path / "sensitivity.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
