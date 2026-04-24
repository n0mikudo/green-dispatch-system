from __future__ import annotations

import json
from pathlib import Path

from src.core.config import resolve_project_path
from src.data.loaders import load_eval_context
from src.io.export_tables import load_solution_from_json
from src.solver.q3.event_models import load_events
from src.solver.q3.rolling_horizon import replan_after_event
from src.solver.q3.state_store import build_dynamic_state


def run_dynamic_simulation(config: dict, output_dir: str | Path, base_plan_path: str | Path, event_file: str | Path) -> dict:
    processed_dir = resolve_project_path(config, config["data"]["processed_dir"])
    context = load_eval_context(processed_dir, config)
    base_solution = load_solution_from_json(base_plan_path)
    dynamic_state = build_dynamic_state(base_solution, context, 0)
    events = load_events(event_file)
    rows = []
    for event in events:
        before = dynamic_state.active_solution.total_cost
        dynamic_state = replan_after_event(dynamic_state, event, context, config)
        rows.append(
            {
                "event_id": event.event_id,
                "event_type": event.event_type.value,
                "delta_cost": dynamic_state.active_solution.total_cost - before,
                "changed_task_count": dynamic_state.active_solution.meta.get("changed_task_count", 0),
            }
        )
    result = {"events": rows}
    target = Path(output_dir) / "dynamic_simulation.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result

