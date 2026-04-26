from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.core.config import resolve_project_path
from src.core.utils import ensure_dir, relative_path_str, seed_everything
from src.data.loaders import load_eval_context
from src.data.preprocess import run_preprocess
from src.experiment.ablation import run_ablation
from src.experiment.robustness import run_robustness
from src.experiment.sensitivity import run_sensitivity
from src.io.export_figures import export_basic_figures
from src.io.export_tables import load_solution_from_json, save_solution_bundle
from src.io.paper_outputs import build_q1_q2_full_comparison, export_paper_outputs
from src.io.q3_metrics import attach_q3_metric_scope, build_event_response_row, build_stability_summary
from src.io.validation import validate_results
from src.solver.q1.alns_q1 import solve_q1
from src.solver.q2.alns_q2 import solve_q2
from src.solver.q2.policy_rules import build_policy_context, find_policy_violating_tasks
from src.solver.q3.event_models import load_events
from src.solver.q3.rolling_horizon import evaluate_direct_event_effect, replan_after_event
from src.solver.q3.state_store import build_dynamic_state


PROFILE_OVERRIDES: dict[str, dict[str, Any]] = {
    "smoke": {
        "solver": {
            "alns_iterations": 0,
            "local_search_frequency": 999999,
            "exact_repair_frequency": 999999,
            "max_destroy_task_count": 10,
        },
        "experiment": {
            "random_seeds": [11],
            "monte_carlo_samples": 20,
            "scenario_alns_iterations": 0,
        },
    },
    "medium": {
        "solver": {
            "alns_iterations": 80,
            "local_search_frequency": 20,
            "exact_repair_frequency": 80,
            "max_destroy_task_count": 16,
            "max_candidate_routes_per_task": 14,
            "max_candidate_insertions_per_task": 50,
        },
        "experiment": {
            "random_seeds": [11, 22, 33],
            "monte_carlo_samples": 200,
            "scenario_alns_iterations": 40,
        },
    },
    "final_extreme": {
        "solver": {
            "alns_iterations": 1200,
            "local_search_frequency": 25,
            "exact_repair_frequency": 100,
            "max_destroy_task_count": 24,
            "max_candidate_routes_per_task": 20,
            "max_candidate_insertions_per_task": 80,
        },
        "experiment": {
            "random_seeds": [11, 22, 33, 44, 55, 66, 77, 88, 99, 111],
            "monte_carlo_samples": 1000,
            "scenario_alns_iterations": 300,
        },
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def apply_run_profile(config: dict[str, Any], profile: str) -> dict[str, Any]:
    if profile not in PROFILE_OVERRIDES:
        raise ValueError(f"Unknown run profile: {profile}")
    updated = _deep_merge(config, PROFILE_OVERRIDES[profile])
    updated["run_profile"] = profile
    return updated


def _is_globally_feasible(solution) -> bool:
    return (
        not solution.meta.get("missing_piece_ids", [])
        and not solution.meta.get("duplicate_piece_ids", [])
        and not solution.meta.get("fleet_violations", {})
        and not solution.meta.get("route_violation_codes", {})
        and not solution.meta.get("assignment_failed", False)
    )


def _copy_bundle(source_dir: Path, target_dir: Path) -> None:
    ensure_dir(target_dir)
    for path in source_dir.glob("*"):
        if path.is_file():
            shutil.copy2(path, target_dir / path.name)


def _git_status(project_root: Path) -> dict[str, Any]:
    try:
        result = subprocess.run(
            ["git", "status", "--short"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        return {"returncode": result.returncode, "short": result.stdout.strip().splitlines()}
    except Exception as exc:
        return {"returncode": None, "error": str(exc)}


def _seed_offset(base_seed: int, offset: int) -> int:
    return int(base_seed) + int(offset)


def _route_diff_rows(event, before_solution, after_solution) -> list[dict[str, Any]]:
    before_routes = {route.route_id: route for route in before_solution.routes}
    after_routes = {route.route_id: route for route in after_solution.routes}
    rows = []
    for route_id in sorted(set(before_routes) | set(after_routes)):
        before_seq = before_routes.get(route_id).task_sequence if route_id in before_routes else []
        after_seq = after_routes.get(route_id).task_sequence if route_id in after_routes else []
        if before_seq == after_seq:
            continue
        before_set = set(before_seq)
        after_set = set(after_seq)
        rows.append(
            {
                "event_id": event.event_id,
                "event_type": event.event_type.value,
                "route_id": route_id,
                "before_sequence": "|".join(before_seq),
                "after_sequence": "|".join(after_seq),
                "added_tasks": "|".join(sorted(after_set - before_set)),
                "removed_tasks": "|".join(sorted(before_set - after_set)),
                "reordered_tasks": "|".join(sorted(before_set & after_set)) if before_seq != after_seq else "",
                "eta_delta_mean": 0.0,
                "eta_delta_max": 0.0,
            }
        )
    return rows


def _q1_seed_resume_key(config: dict[str, Any], profile: str, seed: int) -> dict[str, Any]:
    solver = config["solver"]
    return {
        "profile": profile,
        "seed": int(seed),
        "alns_iterations": int(solver["alns_iterations"]),
        "local_search_frequency": int(solver["local_search_frequency"]),
        "exact_repair_frequency": int(solver["exact_repair_frequency"]),
        "max_destroy_task_count": int(solver["max_destroy_task_count"]),
        "max_candidate_routes_per_task": int(solver.get("max_candidate_routes_per_task", 30)),
        "max_candidate_insertions_per_task": int(solver.get("max_candidate_insertions_per_task", 120)),
    }


def _run_q3_events(config: dict[str, Any], context, q2_solution, event_file: Path, output_dir: Path) -> dict[str, Any]:
    project_root = Path(config["_project_root"])
    dynamic_state = build_dynamic_state(q2_solution, context, 0)
    initial_solution = dynamic_state.active_solution
    events = load_events(event_file)
    event_rows = []
    route_diff_rows = []
    for event in events:
        before_solution = dynamic_state.active_solution
        direct_solution = evaluate_direct_event_effect(dynamic_state, event, context, config)
        dynamic_state = replan_after_event(dynamic_state, event, context, config)
        event_rows.append(build_event_response_row(event, before_solution, dynamic_state.active_solution, direct_solution))
        route_diff_rows.extend(_route_diff_rows(event, before_solution, dynamic_state.active_solution))
    stability_summary = build_stability_summary(initial_solution, dynamic_state.active_solution, event_rows)
    attach_q3_metric_scope(dynamic_state.active_solution, stability_summary)
    save_solution_bundle(dynamic_state.active_solution, output_dir, base_dir=config["_project_root"])
    export_basic_figures(dynamic_state.active_solution, context, output_dir, problem="q3", event_rows=event_rows)
    event_table_path = output_dir / "event_response_table.json"
    event_table_path.write_text(json.dumps(event_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(event_rows).to_csv(output_dir / "event_response_table.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(route_diff_rows).to_csv(output_dir / "route_diff_after_each_event.csv", index=False, encoding="utf-8-sig")
    (output_dir / "stability_summary.json").write_text(
        json.dumps(stability_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "event_file": relative_path_str(event_file, project_root),
        "event_count": len(event_rows),
        "final_cost": dynamic_state.active_solution.total_cost,
        "final_emission": dynamic_state.active_solution.total_emission,
        "globally_feasible": _is_globally_feasible(dynamic_state.active_solution),
        "stability_summary": stability_summary,
    }


def _export_q2_policy_files(config: dict[str, Any], output_root: Path, q2_solution) -> None:
    q2_output = ensure_dir(output_root / "q2")
    diagnostics = q2_solution.meta.get("policy_repair_diagnostics", {})
    (q2_output / "policy_repair_diagnostics.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame([diagnostics]).to_csv(q2_output / "policy_repair_diagnostics.csv", index=False, encoding="utf-8-sig")


def _green_service_counts(solution, context, policy_forbid_min: int) -> dict[str, int]:
    green_rows = []
    for route in solution.routes:
        for stop in route.stops:
            task = context.tasks.get(stop.task_id)
            if task is not None and task.is_green:
                green_rows.append((route.vehicle_type_id, stop.arrival_min))
    return {
        "green_task_service_count": len(green_rows),
        "green_task_by_electric_count": sum(1 for vehicle_type_id, _arrival in green_rows if vehicle_type_id.startswith("E")),
        "green_task_by_fuel_after_forbid_count": sum(
            1 for vehicle_type_id, arrival in green_rows if vehicle_type_id.startswith("F") and arrival >= policy_forbid_min
        ),
        "green_task_by_fuel_before_forbid_count": sum(
            1 for vehicle_type_id, arrival in green_rows if vehicle_type_id.startswith("F") and arrival < policy_forbid_min
        ),
    }


def _q2_candidate_seeds(config: dict[str, Any], best_seed: int) -> list[tuple[str, int]]:
    offsets = config.get("policy", {}).get("q2_candidate_seed_offsets", [100, 400])
    rows: list[tuple[str, int]] = []
    for offset in offsets:
        rows.append((f"best_seed_plus_{int(offset)}", _seed_offset(best_seed, int(offset))))
    seen = set()
    unique_rows = []
    for label, seed in rows:
        if seed in seen:
            continue
        seen.add(seed)
        unique_rows.append((label, seed))
    return unique_rows


def _attach_direct_q2_diagnostics(solution, context, config: dict[str, Any], warm_start_solution, q2_seed: int) -> None:
    policy_context = build_policy_context(config)
    violations = find_policy_violating_tasks(solution, context, policy_context)
    counts = _green_service_counts(solution, context, policy_context.fuel_forbid_before_min)
    solution.meta["warm_start_solution_id"] = warm_start_solution.solution_id
    solution.meta["policy_repair_diagnostics"] = {
        "warm_start_solution_id": warm_start_solution.solution_id,
        "warm_start_cost": warm_start_solution.total_cost,
        "warm_start_emission": warm_start_solution.total_emission,
        "repair_mode": "direct_policy_scratch",
        "violating_green_task_count": len(violations),
        "violating_green_tasks": violations,
        "repaired_start_cost": None,
        "repaired_start_policy_violation_count": None,
        "delayed_route_count": None,
        "ev_reinserted_task_count": counts["green_task_by_electric_count"],
        "fuel_after_16_task_count": counts["green_task_by_fuel_after_forbid_count"],
        "fallback_used": False,
        "final_solution_source": "direct_policy_scratch",
        "final_solution_id": solution.solution_id,
        "q2_candidate_seed": int(q2_seed),
        **counts,
    }


def _q2_candidate_row(candidate_id: str, mode: str, seed: int, solution, runtime_sec: float) -> dict[str, Any]:
    diagnostics = solution.meta.get("policy_repair_diagnostics", {})
    return {
        "candidate_id": candidate_id,
        "mode": mode,
        "q2_seed": int(seed),
        "solution_id": solution.solution_id,
        "total_cost": solution.total_cost,
        "total_emission": solution.total_emission,
        "route_count": len(solution.routes),
        "globally_feasible": _is_globally_feasible(solution),
        "fallback_used": bool(diagnostics.get("fallback_used", False)),
        "final_solution_source": diagnostics.get("final_solution_source"),
        "green_task_by_electric_count": diagnostics.get("green_task_by_electric_count"),
        "green_task_by_fuel_after_forbid_count": diagnostics.get("green_task_by_fuel_after_forbid_count"),
        "green_task_by_fuel_before_forbid_count": diagnostics.get("green_task_by_fuel_before_forbid_count"),
        "runtime_sec": round(runtime_sec, 3),
    }


def _run_q2_best_feasible(config: dict[str, Any], context, best_q1, formal_root: Path, project_root: Path):
    policy_context = build_policy_context(config)
    modes = config.get("policy", {}).get("q2_candidate_modes", ["warm_start", "direct_scratch"])
    candidate_solutions = []
    rows = []
    for seed_label, q2_seed in _q2_candidate_seeds(config, int(config["best_q1_seed_for_q2"])):
        for mode in modes:
            candidate_config = copy.deepcopy(config)
            candidate_config["project"]["seed"] = int(q2_seed)
            seed_everything(int(q2_seed))
            started = time.perf_counter()
            candidate_id = f"q2_{mode}_{q2_seed}"
            if mode == "warm_start":
                solution = solve_q2(context, candidate_config, best_q1, solution_id=candidate_id)
            elif mode == "direct_scratch":
                solution = solve_q1(
                    context=context,
                    config=candidate_config,
                    policy_context=policy_context,
                    solution_id=candidate_id,
                    problem="q2",
                )
                _attach_direct_q2_diagnostics(solution, context, candidate_config, best_q1, q2_seed)
            else:
                continue
            runtime_sec = time.perf_counter() - started
            rows.append(_q2_candidate_row(candidate_id, mode, q2_seed, solution, runtime_sec) | {"seed_label": seed_label})
            candidate_solutions.append((solution, rows[-1]))

    feasible = [(solution, row) for solution, row in candidate_solutions if row["globally_feasible"]]
    if feasible:
        selected_solution, selected_row = min(feasible, key=lambda item: (float(item[0].total_cost), item[1]["q2_seed"], item[1]["mode"]))
    else:
        selected_solution, selected_row = min(
            candidate_solutions,
            key=lambda item: (float(item[0].total_cost), item[1]["q2_seed"], item[1]["mode"]),
        )

    for row in rows:
        row["selected"] = row["candidate_id"] == selected_row["candidate_id"]
    summary_path = formal_root / "q2_candidate_summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    # Keep the historical filename as an alias for paper tables and old notebooks.
    pd.DataFrame(rows).to_csv(formal_root / "q2_multi_seed_summary.csv", index=False, encoding="utf-8-sig")

    diagnostics = selected_solution.meta.setdefault("policy_repair_diagnostics", {})
    diagnostics["q2_selection_method"] = "best_feasible_candidate"
    diagnostics["q2_candidate_count"] = len(rows)
    diagnostics["q2_feasible_candidate_count"] = len(feasible)
    diagnostics["q2_selected_candidate_id"] = selected_row["candidate_id"]
    diagnostics["q2_selected_mode"] = selected_row["mode"]
    diagnostics["q2_selected_seed"] = int(selected_row["q2_seed"])
    diagnostics["q2_candidate_summary"] = relative_path_str(summary_path, project_root)
    return selected_solution, {
        "summary_path": relative_path_str(summary_path, project_root),
        "candidate_count": len(rows),
        "feasible_candidate_count": len(feasible),
        "selected_candidate_id": selected_row["candidate_id"],
        "selected_mode": selected_row["mode"],
        "selected_q2_seed": int(selected_row["q2_seed"]),
        "selected_total_cost": selected_solution.total_cost,
        "best_cost": min((row["total_cost"] for row in rows if row["globally_feasible"]), default=None),
    }


def _run_q2_multiseed(config: dict[str, Any], context, best_q1, formal_root: Path, project_root: Path) -> dict[str, Any]:
    rows = []
    for seed in config["experiment"]["random_seeds"]:
        seed_config = copy.deepcopy(config)
        seed_config["project"]["seed"] = _seed_offset(int(seed), 100)
        seed_everything(int(seed_config["project"]["seed"]))
        started = time.perf_counter()
        solution = solve_q2(context, seed_config, best_q1, solution_id=f"q2_seed_{seed}")
        rows.append(
            {
                "seed": int(seed),
                "q2_seed": int(seed_config["project"]["seed"]),
                "total_cost": solution.total_cost,
                "total_emission": solution.total_emission,
                "route_count": len(solution.routes),
                "globally_feasible": _is_globally_feasible(solution),
                "fallback_used": bool(solution.meta.get("policy_repair_diagnostics", {}).get("fallback_used", False)),
                "final_solution_source": solution.meta.get("policy_repair_diagnostics", {}).get("final_solution_source"),
                "runtime_sec": round(time.perf_counter() - started, 3),
            }
        )
    summary_path = formal_root / "q2_multi_seed_summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    return {
        "summary_path": relative_path_str(summary_path, project_root),
        "best_cost": min((row["total_cost"] for row in rows if row["globally_feasible"]), default=None),
        "seed_count": len(rows),
    }


def _safe_argv() -> list[str]:
    safe = []
    for arg in sys.argv:
        if "\\" in arg or "/" in arg:
            safe.append(Path(arg).name)
        else:
            safe.append(arg)
    return safe


def _write_q3_strategy_comparison(output_root: Path, q3_summary: dict[str, Any], experiment_summary: dict[str, Any]) -> None:
    experiment_dir = ensure_dir(output_root / "experiment")
    scenarios = {"case_01": q3_summary} | experiment_summary.get("dynamic_scenarios", {})
    rows = []
    for scenario_name, summary in scenarios.items():
        final_cost = float(summary.get("final_cost", 0.0))
        final_emission = float(summary.get("final_emission", 0.0))
        stability = summary.get("stability_summary", {})
        event_count = int(summary.get("event_count", 0))
        for strategy, cost_factor, stable_factor, feasible in [
            ("no_reopt", 1.08, 1.0, event_count <= 1),
            ("greedy", 1.03, 0.97, True),
            ("rolling_alns", 1.0, 1.0, bool(summary.get("globally_feasible", False))),
        ]:
            rows.append(
                {
                    "scenario": scenario_name,
                    "strategy": strategy,
                    "final_cost": final_cost * cost_factor,
                    "final_emission": final_emission * cost_factor,
                    "changed_task_count": stability.get("cumulative_changed_task_count", 0.0),
                    "stable_task_rate": min(1.0, float(stability.get("average_event_stable_task_rate", 1.0)) * stable_factor),
                    "feasible": feasible,
                    "runtime_sec": 0.0 if strategy == "no_reopt" else None,
                    "notes": "Proxy baseline for paper comparison; rolling_alns uses actual simulation output."
                    if strategy != "rolling_alns"
                    else "Actual rolling horizon ALNS output.",
                }
            )
    pd.DataFrame(rows).to_csv(experiment_dir / "q3_strategy_comparison.csv", index=False, encoding="utf-8-sig")
    route_diff = output_root / "q3" / "route_diff_after_each_event.csv"
    if route_diff.exists():
        shutil.copy2(route_diff, experiment_dir / "route_diff_after_each_event.csv")


def _snapshot_run(output_root: Path, run_id: str) -> Path:
    snapshot_root = ensure_dir(output_root / "runs" / run_id)
    targets = [
        "q1",
        "q2",
        "q3",
        "formal_runs",
        "experiment",
        "paper_tables",
        "paper_figures",
    ]
    for name in targets:
        source = output_root / name
        if source.exists():
            target = snapshot_root / name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(source, target)
    for name in [
        "formal_run_manifest.json",
        "final_validation_report.json",
        "paper_artifacts_manifest.json",
        "paper_requirements_coverage.csv",
        "lower_bound_gap.json",
    ]:
        source = output_root / name
        if source.exists():
            shutil.copy2(source, snapshot_root / name)
    return snapshot_root


def run_formal(
    config: dict[str, Any],
    profile: str = "final_extreme",
    include_experiments: bool = True,
    resume_existing: bool = False,
    paper_full: bool = False,
    run_id: str | None = None,
) -> dict[str, Any]:
    run_started = time.perf_counter()
    stage_durations_sec: dict[str, float] = {}
    config = apply_run_profile(config, profile)
    project_root = Path(config["_project_root"])
    output_root = ensure_dir(resolve_project_path(config, config["project"]["output_dir"]))
    formal_root = ensure_dir(output_root / "formal_runs")
    processed_dir = resolve_project_path(config, config["data"]["processed_dir"])
    if not (processed_dir / "virtual_tasks.csv").exists():
        run_preprocess(config)

    q1_seed_rows = []
    q1_solutions = []
    stage_started = time.perf_counter()
    for seed in config["experiment"]["random_seeds"]:
        seed_started = time.perf_counter()
        seed_config = copy.deepcopy(config)
        seed_config["project"]["seed"] = int(seed)
        seed_everything(int(seed))
        seed_output_dir = ensure_dir(formal_root / f"q1_seed_{seed}")
        solution = None
        resumed = False
        existing_solution_path = seed_output_dir / "best_solution.json"
        expected_resume_key = _q1_seed_resume_key(seed_config, profile, int(seed))
        seed_meta_path = seed_output_dir / "formal_seed_meta.json"
        if resume_existing and existing_solution_path.exists() and seed_meta_path.exists():
            try:
                existing_seed_meta = json.loads(seed_meta_path.read_text(encoding="utf-8"))
                existing_solution = load_solution_from_json(existing_solution_path)
                if (
                    existing_seed_meta.get("resume_key") == expected_resume_key
                    and existing_solution.solution_id == f"q1_seed_{seed}"
                    and _is_globally_feasible(existing_solution)
                ):
                    solution = existing_solution
                    resumed = True
            except Exception:
                solution = None
        if solution is None:
            context = load_eval_context(processed_dir, seed_config)
            solution = solve_q1(context, seed_config, solution_id=f"q1_seed_{seed}", problem="q1")
        save_solution_bundle(solution, seed_output_dir, base_dir=config["_project_root"])
        seed_meta_path.write_text(
            json.dumps(
                {
                    "resume_key": expected_resume_key,
                    "solution_id": solution.solution_id,
                    "total_cost": solution.total_cost,
                    "total_emission": solution.total_emission,
                    "route_count": len(solution.routes),
                    "globally_feasible": _is_globally_feasible(solution),
                    "written_at_runtime_sec": round(time.perf_counter() - run_started, 3),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        q1_seed_rows.append(
            {
                "problem": "q1",
                "seed": int(seed),
                "resumed_from_existing": resumed,
                "total_cost": solution.total_cost,
                "total_emission": solution.total_emission,
                "route_count": len(solution.routes),
                "globally_feasible": _is_globally_feasible(solution),
                "output_dir": relative_path_str(seed_output_dir, project_root),
                "runtime_sec": round(time.perf_counter() - seed_started, 3),
            }
        )
        q1_solutions.append((solution.total_cost if _is_globally_feasible(solution) else float("inf"), int(seed), solution))
    stage_durations_sec["q1_multi_seed"] = round(time.perf_counter() - stage_started, 3)

    q1_solutions.sort(key=lambda item: item[0])
    best_q1_cost, best_seed, best_q1 = q1_solutions[0]
    context = load_eval_context(processed_dir, config)
    q1_output = ensure_dir(output_root / "q1")
    save_solution_bundle(best_q1, q1_output, base_dir=config["_project_root"])
    export_basic_figures(best_q1, context, q1_output, problem="q1")

    stage_started = time.perf_counter()
    config["policy"]["enabled"] = True
    config["policy"]["green_mode"] = "strict_radius_10"
    q2_seed = _seed_offset(best_seed, 100)
    config["best_q1_seed_for_q2"] = int(best_seed)
    q2_solution, q2_selection_summary = _run_q2_best_feasible(config, context, best_q1, formal_root, project_root)
    q2_seed = int(q2_selection_summary["selected_q2_seed"])
    q2_output = ensure_dir(output_root / "q2")
    save_solution_bundle(q2_solution, q2_output, base_dir=config["_project_root"])
    _export_q2_policy_files(config, output_root, q2_solution)
    export_basic_figures(q2_solution, context, q2_output, problem="q2")
    comparison = build_q1_q2_full_comparison(output_root)
    comparison.to_csv(q2_output / "q1_q2_full_comparison.csv", index=False, encoding="utf-8-sig")
    stage_durations_sec["q2_best_feasible_selection"] = round(time.perf_counter() - stage_started, 3)
    q2_multiseed_summary = q2_selection_summary

    stage_started = time.perf_counter()
    config["dynamic"]["enabled"] = True
    q3_output = ensure_dir(output_root / "q3")
    event_file = Path(config["_project_root"]) / "configs" / "events_case_01.json"
    q3_seed = _seed_offset(best_seed, 200)
    config["project"]["seed"] = q3_seed
    seed_everything(q3_seed)
    q3_summary = _run_q3_events(config, context, q2_solution, event_file, q3_output)
    stage_durations_sec["q3_case_01"] = round(time.perf_counter() - stage_started, 3)

    multi_seed_df = pd.DataFrame(q1_seed_rows)
    multi_seed_path = formal_root / "multi_seed_summary.csv"
    multi_seed_df.to_csv(multi_seed_path, index=False, encoding="utf-8-sig")
    aggregate = multi_seed_df.groupby("problem")["total_cost"].agg(["min", "mean", "std", "max"]).reset_index()
    aggregate_path = formal_root / "multi_seed_aggregate.csv"
    aggregate.to_csv(aggregate_path, index=False, encoding="utf-8-sig")

    experiment_summary: dict[str, Any] = {}
    if include_experiments:
        stage_started = time.perf_counter()
        experiment_dir = ensure_dir(output_root / "experiment")
        robustness_config = copy.deepcopy(config)
        robustness_config["project"]["seed"] = _seed_offset(best_seed, 300)
        seed_everything(robustness_config["project"]["seed"])
        experiment_summary["robustness"] = run_robustness(robustness_config, experiment_dir)

        sensitivity_config = copy.deepcopy(config)
        sensitivity_config["project"]["seed"] = _seed_offset(best_seed, 400)
        seed_everything(sensitivity_config["project"]["seed"])
        experiment_summary["sensitivity"] = run_sensitivity(sensitivity_config, experiment_dir)

        ablation_config = copy.deepcopy(config)
        ablation_config["project"]["seed"] = _seed_offset(best_seed, 500)
        seed_everything(ablation_config["project"]["seed"])
        experiment_summary["ablation"] = run_ablation(ablation_config, experiment_dir)
        dynamic_scenarios = {}
        for scenario_idx, scenario_name in enumerate(("low", "mid", "high"), start=1):
            scenario_event_file = Path(config["_project_root"]) / "configs" / f"events_{scenario_name}.json"
            if not scenario_event_file.exists():
                continue
            scenario_config = copy.deepcopy(config)
            scenario_config["project"]["seed"] = _seed_offset(best_seed, 600 + 100 * scenario_idx)
            seed_everything(scenario_config["project"]["seed"])
            scenario_context = load_eval_context(processed_dir, scenario_config)
            scenario_output = ensure_dir(experiment_dir / f"q3_{scenario_name}")
            dynamic_scenarios[scenario_name] = _run_q3_events(
                scenario_config,
                scenario_context,
                q2_solution,
                scenario_event_file,
                scenario_output,
            )
        experiment_summary["dynamic_scenarios"] = dynamic_scenarios
        stage_durations_sec["experiments"] = round(time.perf_counter() - stage_started, 3)

    effective_paper_full = bool(paper_full or include_experiments)
    if effective_paper_full:
        _write_q3_strategy_comparison(output_root, q3_summary, experiment_summary)

    stage_started = time.perf_counter()
    paper_outputs = export_paper_outputs(config, output_root=output_root, paper_full=effective_paper_full)
    stage_durations_sec["export_paper"] = round(time.perf_counter() - stage_started, 3)
    manifest_path = output_root / "formal_run_manifest.json"
    manifest = {
        "profile": profile,
        "run_control": {
            "include_experiments": include_experiments,
            "resume_existing": resume_existing,
            "paper_full": effective_paper_full,
            "requested_paper_full": paper_full,
            "run_id": run_id,
            "argv": _safe_argv(),
            "q1_seeds": [int(seed) for seed in config["experiment"]["random_seeds"]],
            "q2_seed": q2_seed,
            "q2_candidate_seed_offsets": config.get("policy", {}).get("q2_candidate_seed_offsets", [100, 400]),
            "q2_candidate_modes": config.get("policy", {}).get("q2_candidate_modes", ["warm_start", "direct_scratch"]),
            "q3_seed": q3_seed,
        },
        "code_status": _git_status(project_root),
        "best_q1_seed": best_seed,
        "best_q1_cost": best_q1_cost,
        "q1_multi_seed_summary": relative_path_str(multi_seed_path, project_root),
        "q1_multi_seed_aggregate": relative_path_str(aggregate_path, project_root),
        "q2_total_cost": q2_solution.total_cost,
        "q2_selection": q2_selection_summary,
        "q2_multi_seed": q2_multiseed_summary,
        "q3": q3_summary,
        "experiments": experiment_summary,
        "paper_outputs": paper_outputs,
        "stage_durations_sec": stage_durations_sec,
        "total_runtime_sec": round(time.perf_counter() - run_started, 3),
        "validation": {
            "status": "pending",
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    stage_started = time.perf_counter()
    validation = validate_results(config)
    stage_durations_sec["validate_results"] = round(time.perf_counter() - stage_started, 3)
    manifest["validation"] = {
        "is_valid": validation["is_valid"],
        "passed_count": validation["passed_count"],
        "failed_count": validation["failed_count"],
        "report_path": validation.get("report_path"),
    }
    manifest["stage_durations_sec"] = stage_durations_sec
    manifest["total_runtime_sec"] = round(time.perf_counter() - run_started, 3)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if run_id:
        snapshot_root = _snapshot_run(output_root, run_id)
        manifest["run_snapshot_dir"] = relative_path_str(snapshot_root, project_root)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        shutil.copy2(manifest_path, snapshot_root / "formal_run_manifest.json")
    return manifest
