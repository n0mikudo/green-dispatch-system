from pathlib import Path

from src.core.config import load_config_with_extends, resolve_project_path
from src.data.loaders import load_eval_context
from src.solver.q1.alns_q1 import solve_q1


def test_q1_solver_smoke():
    config = load_config_with_extends(Path("configs/q1.toml"))
    config["solver"]["alns_iterations"] = 0
    context = load_eval_context(resolve_project_path(config, config["data"]["processed_dir"]), config)
    solution = solve_q1(
        context,
        config,
        solution_id="q1_test",
        problem="q1",
        enable_local_search=False,
        enable_exact_repair=False,
    )
    assert solution.total_cost > 0.0
    assert len(solution.routes) > 0
    assert solution.meta.get("fleet_violations", {}) == {}
    assert solution.meta.get("route_violation_codes", {}) == {}
