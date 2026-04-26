from __future__ import annotations

import copy

from src.solver.q1.alns_q1 import solve_q1


def _is_globally_feasible(solution) -> bool:
    return (
        not solution.meta.get("fleet_violations", {})
        and not solution.meta.get("route_violation_codes", {})
        and not solution.meta.get("assignment_failed", False)
    )


def run_real_time_alns(
    context,
    config: dict,
    policy_context,
    dynamic_context,
    initial_routes,
    required_piece_ids,
    baseline_solution,
    locked_task_ids,
    severity: str,
):
    local_config = copy.deepcopy(config)
    if severity == "low":
        local_config["solver"]["alns_iterations"] = min(100, int(config["solver"]["alns_iterations"]))
        local_config["solver"]["max_candidate_routes_per_task"] = min(
            10, int(config["solver"].get("max_candidate_routes_per_task", 30))
        )
        local_config["solver"]["max_candidate_insertions_per_task"] = min(
            35, int(config["solver"].get("max_candidate_insertions_per_task", 100))
        )
        local_config["solver"]["max_destroy_task_count"] = min(8, int(config["solver"].get("max_destroy_task_count", 20)))
        time_limit_sec = float(config["dynamic"].get("replanning_budget_sec_low", 5))
    elif severity == "mid":
        local_config["solver"]["alns_iterations"] = min(300, int(config["solver"]["alns_iterations"]))
        local_config["solver"]["max_candidate_routes_per_task"] = min(
            14, int(config["solver"].get("max_candidate_routes_per_task", 30))
        )
        local_config["solver"]["max_candidate_insertions_per_task"] = min(
            55, int(config["solver"].get("max_candidate_insertions_per_task", 100))
        )
        local_config["solver"]["max_destroy_task_count"] = min(12, int(config["solver"].get("max_destroy_task_count", 20)))
        time_limit_sec = float(config["dynamic"].get("replanning_budget_sec_mid", 20))
    else:
        local_config["solver"]["alns_iterations"] = min(600, int(config["solver"]["alns_iterations"]))
        local_config["solver"]["max_candidate_routes_per_task"] = min(
            20, int(config["solver"].get("max_candidate_routes_per_task", 30))
        )
        local_config["solver"]["max_candidate_insertions_per_task"] = min(
            80, int(config["solver"].get("max_candidate_insertions_per_task", 100))
        )
        local_config["solver"]["max_destroy_task_count"] = min(16, int(config["solver"].get("max_destroy_task_count", 20)))
        time_limit_sec = float(config["dynamic"].get("replanning_budget_sec_high", 60))

    if bool(config.get("dynamic", {}).get("preserve_vehicle_assignment", False)):
        local_config["solver"]["fleet_assignment_mode"] = "fixed"

    solution = solve_q1(
        context=context,
        config=local_config,
        policy_context=policy_context,
        solution_id="q3_replanned",
        initial_routes=initial_routes,
        problem="q3",
        required_piece_ids=required_piece_ids,
        baseline_solution=baseline_solution,
        dynamic_context=dynamic_context,
        locked_task_ids=locked_task_ids,
        enable_local_search=False,
        enable_exact_repair=False,
        time_limit_sec=time_limit_sec,
    )
    if _is_globally_feasible(solution):
        return solution

    retry_config = copy.deepcopy(local_config)
    retry_config["solver"]["alns_iterations"] = max(5, int(local_config["solver"]["alns_iterations"]))
    return solve_q1(
        context=context,
        config=retry_config,
        policy_context=policy_context,
        solution_id="q3_replanned",
        initial_routes=initial_routes,
        problem="q3",
        required_piece_ids=required_piece_ids,
        baseline_solution=baseline_solution,
        dynamic_context=dynamic_context,
        locked_task_ids=locked_task_ids,
        enable_local_search=False,
        enable_exact_repair=False,
        time_limit_sec=time_limit_sec,
    )
