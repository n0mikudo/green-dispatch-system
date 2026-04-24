from pathlib import Path

from src.core.config import load_config_with_extends, resolve_project_path
from src.data.loaders import load_eval_context
from src.solver.q1.alns_q1 import solve_q1
from src.solver.q2.alns_q2 import solve_q2


def test_q2_policy_smoke():
    config = load_config_with_extends(Path("configs/q2.toml"))
    config["solver"]["alns_iterations"] = 0
    context = load_eval_context(resolve_project_path(config, config["data"]["processed_dir"]), config)
    q1 = solve_q1(context, config, solution_id="q1_q2_test", problem="q1", enable_local_search=False, enable_exact_repair=False)
    q2 = solve_q2(context, config, q1, solution_id="q2_test")
    assert sum(len(v) for v in q2.meta.get("route_violation_codes", {}).values()) == 0
    assert q2.meta.get("fleet_violations", {}) == {}
