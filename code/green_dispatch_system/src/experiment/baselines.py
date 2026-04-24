from __future__ import annotations

import json
from pathlib import Path

from src.core.config import resolve_project_path
from src.data.loaders import load_eval_context
from src.eval.feasibility import evaluate_solution
from src.solver.common.initial_solution import build_initial_solutions
from src.solver.q1.alns_q1 import solve_q1
from src.solver.q2.policy_rules import build_policy_context


def run_baselines(config: dict, output_dir: str | Path) -> dict:
    processed_dir = resolve_project_path(config, config["data"]["processed_dir"])
    context = load_eval_context(processed_dir, config)
    policy_context = build_policy_context(config) if bool(config["policy"]["enabled"]) else None
    initial_candidates = build_initial_solutions(context, config, policy_context=policy_context)
    baseline_scores = {}
    for idx, candidate in enumerate(initial_candidates):
        solution = evaluate_solution(candidate, context, f"baseline_{idx}", "baseline", policy_context=policy_context)
        baseline_scores[f"initial_{idx}"] = {
            "total_cost": solution.total_cost,
            "total_emission": solution.total_emission,
            "route_count": len(solution.routes),
            "violations": solution.meta,
        }
    hybrid_solution = solve_q1(context, config, policy_context=policy_context, solution_id="baseline_q1")
    baseline_scores["hybrid_alns"] = {
        "total_cost": hybrid_solution.total_cost,
        "total_emission": hybrid_solution.total_emission,
        "route_count": len(hybrid_solution.routes),
    }
    target = Path(output_dir) / "baselines.json"
    target.write_text(json.dumps(baseline_scores, ensure_ascii=False, indent=2), encoding="utf-8")
    return baseline_scores

