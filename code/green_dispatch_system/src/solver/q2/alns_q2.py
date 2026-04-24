from __future__ import annotations

import copy

from src.core.models import EvalContext, StaticSolution
from src.solver.q2.warm_start_q2 import solution_to_route_drafts
from src.solver.q1.alns_q1 import solve_q1
from .policy_rules import build_policy_context
from .targeted_repair_q2 import enforce_policy_feasibility, targeted_policy_repair


def _is_globally_feasible(solution: StaticSolution) -> bool:
    return (
        not solution.meta.get("fleet_violations", {})
        and not solution.meta.get("route_violation_codes", {})
        and not solution.meta.get("assignment_failed", False)
    )


def solve_q2(
    context: EvalContext,
    config: dict,
    warm_start_solution: StaticSolution,
    solution_id: str = "q2_best",
) -> StaticSolution:
    policy_context = build_policy_context(config)
    repaired_start = targeted_policy_repair(warm_start_solution, context, policy_context)
    q2_solution = solve_q1(
        context=context,
        config=config,
        policy_context=policy_context,
        solution_id=solution_id,
        initial_routes=repaired_start,
        problem="q2",
    )

    if not _is_globally_feasible(q2_solution):
        feasible_routes = enforce_policy_feasibility(solution_to_route_drafts(q2_solution), context, policy_context)
        retry_config = copy.deepcopy(config)
        retry_config["solver"]["alns_iterations"] = max(3, int(config["solver"]["alns_iterations"]))
        q2_solution = solve_q1(
            context=context,
            config=retry_config,
            policy_context=policy_context,
            solution_id=solution_id,
            initial_routes=feasible_routes,
            problem="q2",
        )

    if not _is_globally_feasible(q2_solution):
        scratch_config = copy.deepcopy(config)
        scratch_config["solver"]["alns_iterations"] = max(5, int(config["solver"]["alns_iterations"]))
        scratch_solution = solve_q1(
            context=context,
            config=scratch_config,
            policy_context=policy_context,
            solution_id=f"{solution_id}_scratch",
            problem="q2",
        )
        if _is_globally_feasible(scratch_solution):
            q2_solution = scratch_solution

    q2_solution.meta["warm_start_solution_id"] = warm_start_solution.solution_id
    return q2_solution
