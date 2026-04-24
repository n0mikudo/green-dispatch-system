from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.core.config import load_config_with_extends, resolve_project_path
from src.core.result_models import SolverRunSummary
from src.core.utils import ensure_dir, relative_path_str, seed_everything
from src.data.loaders import load_eval_context
from src.data.preprocess import run_preprocess
from src.io.export_figures import export_basic_figures
from src.io.export_tables import load_solution_from_json, save_solution_bundle
from src.solver.q1.alns_q1 import solve_q1
from src.solver.q2.alns_q2 import solve_q2
from src.solver.q2.policy_rules import build_policy_context
from src.solver.q3.event_models import load_events
from src.solver.q3.rolling_horizon import replan_after_event
from src.solver.q3.state_store import build_dynamic_state


def _ensure_processed(config: dict) -> None:
    processed_dir = resolve_project_path(config, config["data"]["processed_dir"])
    if not (processed_dir / "virtual_tasks.csv").exists():
        run_preprocess(config)


def _apply_iteration_override(config: dict, args) -> dict:
    if getattr(args, "iterations", None) is None:
        return config
    updated = copy.deepcopy(config)
    updated["solver"]["alns_iterations"] = int(args.iterations)
    return updated


def cmd_preprocess(args) -> dict:
    config = load_config_with_extends(args.config)
    summary = run_preprocess(config)
    return {"preprocess": summary.metrics}


def cmd_solve_q1(args) -> dict:
    config = _apply_iteration_override(load_config_with_extends(args.config), args)
    seed_everything(int(config["project"]["seed"]))
    _ensure_processed(config)
    context = load_eval_context(resolve_project_path(config, config["data"]["processed_dir"]), config)
    policy_context = build_policy_context(config) if bool(config["policy"]["enabled"]) else None
    solution = solve_q1(context, config, policy_context=policy_context, solution_id="q1_best", problem="q1")
    output_dir = resolve_project_path(config, f"{config['project']['output_dir']}/q1")
    summary = save_solution_bundle(solution, output_dir, base_dir=config["_project_root"])
    export_basic_figures(solution, context, output_dir, problem="q1")
    return asdict(summary)


def cmd_solve_q2(args) -> dict:
    config = _apply_iteration_override(load_config_with_extends(args.config), args)
    seed_everything(int(config["project"]["seed"]))
    _ensure_processed(config)
    context = load_eval_context(resolve_project_path(config, config["data"]["processed_dir"]), config)
    warm_start_solution = load_solution_from_json(args.warm_start)
    solution = solve_q2(context, config, warm_start_solution, solution_id="q2_best")
    output_dir = resolve_project_path(config, f"{config['project']['output_dir']}/q2")
    summary = save_solution_bundle(solution, output_dir, base_dir=config["_project_root"])
    export_basic_figures(solution, context, output_dir, problem="q2")
    comparison_rows = [
        {
            "metric": "total_cost",
            "q1": warm_start_solution.total_cost,
            "q2": solution.total_cost,
            "delta": solution.total_cost - warm_start_solution.total_cost,
        },
        {
            "metric": "total_emission",
            "q1": warm_start_solution.total_emission,
            "q2": solution.total_emission,
            "delta": solution.total_emission - warm_start_solution.total_emission,
        },
        {
            "metric": "route_count",
            "q1": len(warm_start_solution.routes),
            "q2": len(solution.routes),
            "delta": len(solution.routes) - len(warm_start_solution.routes),
        },
    ]
    comparison_path = output_dir / "q1_q2_comparison.csv"
    pd.DataFrame(comparison_rows).to_csv(comparison_path, index=False, encoding="utf-8-sig")
    result = asdict(summary)
    result["comparison_path"] = relative_path_str(comparison_path, config["_project_root"])
    return result


def cmd_simulate_q3(args) -> dict:
    config = _apply_iteration_override(load_config_with_extends(args.config), args)
    seed_everything(int(config["project"]["seed"]))
    _ensure_processed(config)
    context = load_eval_context(resolve_project_path(config, config["data"]["processed_dir"]), config)
    base_solution = load_solution_from_json(args.base_plan)
    dynamic_state = build_dynamic_state(base_solution, context, 0)
    events = load_events(args.event_file)
    event_rows = []
    for event in events:
        before_cost = dynamic_state.active_solution.total_cost
        dynamic_state = replan_after_event(dynamic_state, event, context, config)
        after_cost = dynamic_state.active_solution.total_cost
        event_rows.append(
            {
                "event_id": event.event_id,
                "event_type": event.event_type.value,
                "event_time_min": event.event_time_min,
                "delta_cost": after_cost - before_cost,
                "changed_task_count": dynamic_state.active_solution.meta.get("changed_task_count", 0),
                "changed_piece_count": dynamic_state.active_solution.meta.get("changed_piece_count", 0),
                "new_route_count": dynamic_state.active_solution.meta.get("new_route_count", 0),
                "existing_task_eta_change_total": dynamic_state.active_solution.meta.get("existing_task_eta_change_total", 0.0),
                "existing_task_service_start_change_total": dynamic_state.active_solution.meta.get(
                    "existing_task_service_start_change_total", 0.0
                ),
                "new_task_count": dynamic_state.active_solution.meta.get("new_task_count", 0),
                "new_task_eta_total": dynamic_state.active_solution.meta.get("new_task_eta_total", 0.0),
                "new_task_eta_avg": dynamic_state.active_solution.meta.get("new_task_eta_avg", 0.0),
            }
        )
    output_dir = resolve_project_path(config, f"{config['project']['output_dir']}/q3")
    summary = save_solution_bundle(dynamic_state.active_solution, output_dir, base_dir=config["_project_root"])
    export_basic_figures(dynamic_state.active_solution, context, output_dir, problem="q3", event_rows=event_rows)
    event_table_path = ensure_dir(output_dir) / "event_response_table.json"
    event_table_path.write_text(json.dumps(event_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    result = asdict(summary)
    result["event_response_table_path"] = relative_path_str(event_table_path, config["_project_root"])
    stability_summary_path = ensure_dir(output_dir) / "stability_summary.json"
    stability_summary = {
        "final_plan_change_cost": dynamic_state.active_solution.meta.get("plan_change_cost", 0.0),
        "final_changed_task_count": dynamic_state.active_solution.meta.get("changed_task_count", 0),
        "final_changed_piece_count": dynamic_state.active_solution.meta.get("changed_piece_count", 0),
        "final_existing_task_eta_change_total": dynamic_state.active_solution.meta.get("existing_task_eta_change_total", 0.0),
        "final_existing_task_service_start_change_total": dynamic_state.active_solution.meta.get(
            "existing_task_service_start_change_total", 0.0
        ),
        "final_new_task_count": dynamic_state.active_solution.meta.get("new_task_count", 0),
        "final_new_task_eta_total": dynamic_state.active_solution.meta.get("new_task_eta_total", 0.0),
        "final_new_task_eta_avg": dynamic_state.active_solution.meta.get("new_task_eta_avg", 0.0),
        "final_new_route_count": dynamic_state.active_solution.meta.get("new_route_count", 0),
        "event_count": len(event_rows),
    }
    stability_summary_path.write_text(json.dumps(stability_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    result["stability_summary_path"] = relative_path_str(stability_summary_path, config["_project_root"])
    return result


def cmd_run_experiment(args) -> dict:
    config = _apply_iteration_override(load_config_with_extends(args.config), args)
    seed_everything(int(config["project"]["seed"]))
    _ensure_processed(config)
    from src.experiment.baselines import run_baselines
    from src.experiment.robustness import run_robustness
    from src.experiment.sensitivity import run_sensitivity

    output_dir = resolve_project_path(config, f"{config['project']['output_dir']}/experiment")
    baselines = run_baselines(config, output_dir)
    robustness = run_robustness(config, output_dir)
    sensitivity = run_sensitivity(config, output_dir)
    result = {
        "baselines": baselines,
        "robustness": robustness,
        "sensitivity": sensitivity,
    }
    (Path(output_dir) / "experiment_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Green dispatch system CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    preprocess_parser = subparsers.add_parser("preprocess")
    preprocess_parser.add_argument("--config", required=True)
    preprocess_parser.set_defaults(func=cmd_preprocess)

    q1_parser = subparsers.add_parser("solve-q1")
    q1_parser.add_argument("--config", required=True)
    q1_parser.add_argument("--iterations", type=int)
    q1_parser.set_defaults(func=cmd_solve_q1)

    q2_parser = subparsers.add_parser("solve-q2")
    q2_parser.add_argument("--config", required=True)
    q2_parser.add_argument("--warm-start", required=True)
    q2_parser.add_argument("--iterations", type=int)
    q2_parser.set_defaults(func=cmd_solve_q2)

    q3_parser = subparsers.add_parser("simulate-q3")
    q3_parser.add_argument("--config", required=True)
    q3_parser.add_argument("--base-plan", required=True)
    q3_parser.add_argument("--event-file", required=True)
    q3_parser.add_argument("--iterations", type=int)
    q3_parser.set_defaults(func=cmd_simulate_q3)

    experiment_parser = subparsers.add_parser("run-experiment")
    experiment_parser.add_argument("--config", required=True)
    experiment_parser.add_argument("--iterations", type=int)
    experiment_parser.set_defaults(func=cmd_run_experiment)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    result = args.func(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
