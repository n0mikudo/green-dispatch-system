from pathlib import Path

from src.core.config import load_config_with_extends, resolve_project_path
from src.data.loaders import load_eval_context
from src.solver.q1.alns_q1 import solve_q1
from src.solver.q2.alns_q2 import solve_q2
from src.solver.q3.event_models import load_events
from src.solver.q3.rolling_horizon import replan_after_event
from src.solver.q3.state_store import build_dynamic_state


def test_q3_event_smoke():
    config = load_config_with_extends(Path("configs/q3.toml"))
    config["solver"]["alns_iterations"] = 0
    context = load_eval_context(resolve_project_path(config, config["data"]["processed_dir"]), config)
    q1 = solve_q1(context, config, solution_id="q1_q3_test", problem="q1", enable_local_search=False, enable_exact_repair=False)
    q2 = solve_q2(context, config, q1, solution_id="q2_q3_test")
    state = build_dynamic_state(q2, context, 0)
    event = load_events(Path("configs/events_case_01.json"))[0]
    new_state = replan_after_event(state, event, context, config)
    assert len(new_state.event_log) == 1
    assert new_state.active_solution.total_cost > 0.0
    assert new_state.active_solution.meta.get("fleet_violations", {}) == {}
    assert new_state.active_solution.meta.get("route_violation_codes", {}) == {}
    assert new_state.active_solution.meta.get("changed_task_count", 0) <= len(context.tasks)
    assert len(new_state.active_solution.routes) <= 185
