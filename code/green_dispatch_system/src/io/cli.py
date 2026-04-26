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
from src.io.paper_outputs import build_q1_q2_full_comparison, export_paper_outputs
from src.io.q3_metrics import attach_q3_metric_scope, build_event_response_row, build_stability_summary
from src.io.validation import validate_results
from src.experiment.formal_run import apply_run_profile, run_formal
from src.solver.q1.alns_q1 import solve_q1
from src.solver.q2.alns_q2 import solve_q2
from src.solver.q2.policy_rules import build_policy_context
from src.solver.q3.event_models import load_events
from src.solver.q3.rolling_horizon import evaluate_direct_event_effect, replan_after_event
from src.solver.q3.state_store import build_dynamic_state


def _ensure_processed(config: dict) -> None:
    processed_dir = resolve_project_path(config, config["data"]["processed_dir"])
    if not (processed_dir / "virtual_tasks.csv").exists():
        run_preprocess(config)


def _apply_iteration_override(config: dict, args) -> dict:
    updated = copy.deepcopy(config)
    if getattr(args, "profile", None):
        updated = apply_run_profile(updated, args.profile)
    if getattr(args, "seed", None) is not None:
        updated["project"]["seed"] = int(args.seed)
    if getattr(args, "iterations", None) is not None:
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
    full_comparison = build_q1_q2_full_comparison(resolve_project_path(config, config["project"]["output_dir"]))
    full_comparison_path = output_dir / "q1_q2_full_comparison.csv"
    full_comparison.to_csv(full_comparison_path, index=False, encoding="utf-8-sig")
    result = asdict(summary)
    result["comparison_path"] = relative_path_str(comparison_path, config["_project_root"])
    result["full_comparison_path"] = relative_path_str(full_comparison_path, config["_project_root"])
    return result


def cmd_simulate_q3(args) -> dict:
    config = _apply_iteration_override(load_config_with_extends(args.config), args)
    seed_everything(int(config["project"]["seed"]))
    _ensure_processed(config)
    context = load_eval_context(resolve_project_path(config, config["data"]["processed_dir"]), config)
    base_solution = load_solution_from_json(args.base_plan)
    dynamic_state = build_dynamic_state(base_solution, context, 0)
    initial_solution = dynamic_state.active_solution
    events = load_events(args.event_file)
    event_rows = []
    for event in events:
        before_solution = dynamic_state.active_solution
        direct_solution = evaluate_direct_event_effect(dynamic_state, event, context, config)
        dynamic_state = replan_after_event(dynamic_state, event, context, config)
        event_rows.append(build_event_response_row(event, before_solution, dynamic_state.active_solution, direct_solution))
    output_name = getattr(args, "output_name", None) or "q3"
    output_dir = resolve_project_path(config, f"{config['project']['output_dir']}/{output_name}")
    stability_summary = build_stability_summary(initial_solution, dynamic_state.active_solution, event_rows)
    attach_q3_metric_scope(dynamic_state.active_solution, stability_summary)
    summary = save_solution_bundle(dynamic_state.active_solution, output_dir, base_dir=config["_project_root"])
    export_basic_figures(dynamic_state.active_solution, context, output_dir, problem="q3", event_rows=event_rows)
    event_table_path = ensure_dir(output_dir) / "event_response_table.json"
    event_table_path.write_text(json.dumps(event_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(event_rows).to_csv(ensure_dir(output_dir) / "event_response_table.csv", index=False, encoding="utf-8-sig")
    result = asdict(summary)
    result["event_response_table_path"] = relative_path_str(event_table_path, config["_project_root"])
    stability_summary_path = ensure_dir(output_dir) / "stability_summary.json"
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


def cmd_validate_results(args) -> dict:
    config = load_config_with_extends(args.config)
    return validate_results(config)


def cmd_export_paper(args) -> dict:
    config = load_config_with_extends(args.config)
    return export_paper_outputs(config, output_root=args.run_dir, paper_full=args.paper_full)


def cmd_run_formal(args) -> dict:
    config = load_config_with_extends(args.config)
    return run_formal(
        config,
        profile=args.profile,
        include_experiments=not args.skip_experiments,
        resume_existing=args.resume_existing,
        paper_full=args.paper_full,
        run_id=args.run_id,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Green dispatch system CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    preprocess_parser = subparsers.add_parser("preprocess")
    preprocess_parser.add_argument("--config", required=True)
    preprocess_parser.set_defaults(func=cmd_preprocess)

    q1_parser = subparsers.add_parser("solve-q1")
    q1_parser.add_argument("--config", required=True)
    q1_parser.add_argument("--iterations", type=int)
    q1_parser.add_argument("--profile", choices=["smoke", "medium", "final_extreme"])
    q1_parser.set_defaults(func=cmd_solve_q1)

    q2_parser = subparsers.add_parser("solve-q2")
    q2_parser.add_argument("--config", required=True)
    q2_parser.add_argument("--warm-start", required=True)
    q2_parser.add_argument("--iterations", type=int)
    q2_parser.add_argument("--profile", choices=["smoke", "medium", "final_extreme"])
    q2_parser.set_defaults(func=cmd_solve_q2)

    q3_parser = subparsers.add_parser("simulate-q3")
    q3_parser.add_argument("--config", required=True)
    q3_parser.add_argument("--base-plan", required=True)
    q3_parser.add_argument("--event-file", required=True)
    q3_parser.add_argument("--output-name", default="q3")
    q3_parser.add_argument("--iterations", type=int)
    q3_parser.add_argument("--profile", choices=["smoke", "medium", "final_extreme"])
    q3_parser.add_argument("--seed", type=int)
    q3_parser.set_defaults(func=cmd_simulate_q3)

    experiment_parser = subparsers.add_parser("run-experiment")
    experiment_parser.add_argument("--config", required=True)
    experiment_parser.add_argument("--iterations", type=int)
    experiment_parser.add_argument("--profile", choices=["smoke", "medium", "final_extreme"])
    experiment_parser.set_defaults(func=cmd_run_experiment)

    validate_parser = subparsers.add_parser("validate-results")
    validate_parser.add_argument("--config", required=True)
    validate_parser.set_defaults(func=cmd_validate_results)

    paper_parser = subparsers.add_parser("export-paper")
    paper_parser.add_argument("--config", required=True)
    paper_parser.add_argument("--run-dir")
    paper_parser.add_argument("--paper-full", action="store_true")
    paper_parser.set_defaults(func=cmd_export_paper)

    formal_parser = subparsers.add_parser("run-formal")
    formal_parser.add_argument("--config", required=True)
    formal_parser.add_argument("--profile", choices=["smoke", "medium", "final_extreme"], default="final_extreme")
    formal_parser.add_argument("--skip-experiments", action="store_true")
    formal_parser.add_argument("--paper-full", action="store_true")
    formal_parser.add_argument("--run-id")
    formal_parser.add_argument(
        "--resume-existing",
        action="store_true",
        help="Reuse feasible existing outputs/formal_runs/q1_seed_*/best_solution.json files.",
    )
    formal_parser.set_defaults(func=cmd_run_formal)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    result = args.func(args)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
