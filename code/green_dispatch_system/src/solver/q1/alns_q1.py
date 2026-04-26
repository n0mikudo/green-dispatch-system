from __future__ import annotations

import math
import random
import time
from collections import Counter, defaultdict

from src.core.models import EvalContext, PolicyContext, RouteDraft, StaticSolution
from src.eval.feasibility import evaluate_solution
from src.eval.route_evaluator import evaluate_route
from src.solver.common.acceptance import accept_solution
from src.solver.common.adaptive_weights import update_operator_weights
from src.solver.common.initial_solution import build_initial_solutions
from src.solver.common.operator_registry import weighted_choice
from src.solver.common.solution_ops import (
    append_new_route,
    clone_routes,
    compact_routes,
    customer_task_groups,
    next_route_id,
    register_split_tasks,
    remove_task_ids,
)
from src.solver.common.fleet_assignment import assign_routes_to_fleet, greedy_assign_routes_to_fleet
from .exact_repair_q1 import exact_repair_small_routes
from .local_search_q1 import run_local_search


def _objective(solution: StaticSolution) -> float:
    meta = solution.meta
    return (
        solution.total_cost
        + meta.get("plan_change_cost", 0.0)
        + 1_000_000.0 * len(meta.get("missing_piece_ids", []))
        + 1_000_000.0 * len(meta.get("duplicate_piece_ids", []))
        + 500_000.0 * sum(meta.get("fleet_violations", {}).values())
        + 100_000.0 * sum(len(values) for values in meta.get("route_violation_codes", {}).values())
    )


def _evaluate_routes(
    routes: list[RouteDraft],
    context: EvalContext,
    policy_context: PolicyContext | None,
    solution_id: str,
    problem: str = "q1",
    required_piece_ids: set[str] | None = None,
    baseline_solution: StaticSolution | None = None,
    dynamic_context=None,
    fleet_assignment_mode: str = "min_cost_flow",
) -> StaticSolution:
    compacted_routes = compact_routes(routes)
    if fleet_assignment_mode == "fixed":
        fixed_solution = evaluate_solution(
            compacted_routes,
            context,
            solution_id=solution_id,
            problem=problem,
            policy_context=policy_context,
            required_piece_ids=required_piece_ids,
            baseline_solution=baseline_solution,
            dynamic_context=dynamic_context,
        )
        fixed_solution.meta["assignment_map"] = {
            route.route_id: route.vehicle_type_id for route in compacted_routes
        }
        return fixed_solution
    if fleet_assignment_mode == "greedy":
        assignment = greedy_assign_routes_to_fleet(compacted_routes, context, policy_context)
    else:
        assignment = assign_routes_to_fleet(compacted_routes, context, policy_context)
    if not assignment.feasible:
        infeasible_solution = evaluate_solution(
            compacted_routes,
            context,
            solution_id=solution_id,
            problem=problem,
            policy_context=policy_context,
            required_piece_ids=required_piece_ids,
            baseline_solution=baseline_solution,
            dynamic_context=dynamic_context,
        )
        infeasible_solution.total_cost = 1e12
        infeasible_solution.meta["assignment_failed"] = True
        infeasible_solution.meta["unassigned_route_ids"] = assignment.unassigned_route_ids
        infeasible_solution.meta["fleet_violations"] = {
            "__assignment_failed__": len(assignment.unassigned_route_ids) or max(1, len(compacted_routes))
        }
        return infeasible_solution

    assigned_solution = evaluate_solution(
        assignment.assigned_routes,
        context,
        solution_id=solution_id,
        problem=problem,
        policy_context=policy_context,
        required_piece_ids=required_piece_ids,
        baseline_solution=baseline_solution,
        dynamic_context=dynamic_context,
    )
    assigned_solution.routes = assignment.route_plans
    assigned_solution.route_ids = [plan.route_id for plan in assignment.route_plans]
    assigned_solution.used_vehicle_count = {
        vehicle_type_id: sum(1 for plan in assignment.route_plans if plan.vehicle_type_id == vehicle_type_id)
        for vehicle_type_id in context.vehicles
        if any(plan.vehicle_type_id == vehicle_type_id for plan in assignment.route_plans)
    }
    assigned_solution.total_cost = sum(plan.cost_breakdown.total_cost for plan in assignment.route_plans)
    assigned_solution.total_emission = sum(plan.cost_breakdown.total_emission_kg for plan in assignment.route_plans)
    assigned_solution.meta["assignment_map"] = assignment.assignment_map
    return assigned_solution


def _route_only_objective(route_draft: RouteDraft, context: EvalContext, policy_context: PolicyContext | None) -> float:
    if not route_draft.task_sequence:
        return 0.0
    best_objective = math.inf
    for vehicle_type_id in sorted(context.vehicles):
        candidate = route_draft.clone()
        candidate.vehicle_type_id = vehicle_type_id
        route_plan = evaluate_route(candidate, context, policy_context=policy_context)
        objective = route_plan.cost_breakdown.total_cost + 100_000.0 * len(route_plan.violation_codes)
        best_objective = min(best_objective, objective)
    return best_objective


def _max_fleet_capacity(context: EvalContext) -> tuple[float, float]:
    return (
        max(vehicle.capacity_weight for vehicle in context.vehicles.values()),
        max(vehicle.capacity_volume for vehicle in context.vehicles.values()),
    )


def _route_load(route: RouteDraft, context: EvalContext) -> tuple[float, float]:
    return (
        sum(context.tasks[task_id].weight for task_id in route.task_sequence),
        sum(context.tasks[task_id].volume for task_id in route.task_sequence),
    )


def _enforce_capacity_feasibility(
    routes: list[RouteDraft],
    context: EvalContext,
    policy_context: PolicyContext | None,
) -> list[RouteDraft]:
    repaired: list[RouteDraft] = []
    for route in routes:
        route_plan = evaluate_route(route, context, policy_context=policy_context)
        if not any(code in {"OVER_WEIGHT", "OVER_VOLUME"} for code in route_plan.violation_codes):
            repaired.append(route)
            continue

        bins: list[list[str]] = []
        bin_weight: list[float] = []
        bin_volume: list[float] = []
        for task_id in route.task_sequence:
            task = context.tasks[task_id]
            placed = False
            for idx in range(len(bins)):
                if bin_weight[idx] + task.weight <= 3000.0 + 1e-9 and bin_volume[idx] + task.volume <= 15.0 + 1e-9:
                    bins[idx].append(task_id)
                    bin_weight[idx] += task.weight
                    bin_volume[idx] += task.volume
                    placed = True
                    break
            if not placed:
                bins.append([task_id])
                bin_weight.append(task.weight)
                bin_volume.append(task.volume)

        for bin_idx, task_ids in enumerate(bins):
            new_route = RouteDraft(
                route_id=route.route_id if bin_idx == 0 else next_route_id(repaired + routes),
                vehicle_type_id=route.vehicle_type_id,
                departure_min=route.departure_min,
                task_sequence=task_ids,
            )
            repaired.append(new_route)
    return compact_routes(repaired)


def _select_remove_count(routes: list[RouteDraft], config: dict, removable_task_ids: set[str] | None = None) -> int:
    task_count = max(
        1,
        len(removable_task_ids) if removable_task_ids is not None else sum(len(route.task_sequence) for route in routes),
    )
    lower = max(1, int(math.ceil(task_count * float(config["solver"]["destroy_ratio_min"]))))
    upper = max(lower, int(math.ceil(task_count * float(config["solver"]["destroy_ratio_max"]))))
    max_destroy = int(config["solver"].get("max_destroy_task_count", upper))
    upper = max(1, min(upper, max_destroy, task_count))
    lower = min(lower, upper)
    return random.randint(lower, upper)


def _task_similarity(task_id_a: str, task_id_b: str, context: EvalContext) -> float:
    task_a = context.tasks[task_id_a]
    task_b = context.tasks[task_id_b]
    distance = context.distance_matrix[task_a.customer_id][task_b.customer_id]
    tw_gap = abs((task_a.tw_start_min + task_a.tw_end_min) / 2 - (task_b.tw_start_min + task_b.tw_end_min) / 2)
    demand_gap = abs(task_a.weight - task_b.weight)
    same_customer_bonus = 0.0 if task_a.customer_id != task_b.customer_id else -100.0
    return distance + 0.2 * tw_gap + 0.01 * demand_gap + same_customer_bonus


def _random_removal(routes, _solution, _context, remove_count, locked_task_ids=None):
    locked_task_ids = locked_task_ids or set()
    all_tasks = [task_id for route in routes for task_id in route.task_sequence if task_id not in locked_task_ids]
    if not all_tasks:
        return clone_routes(routes), []
    remove_ids = set(random.sample(all_tasks, min(remove_count, len(all_tasks))))
    return remove_task_ids(routes, remove_ids)


def _route_removal(routes, solution, _context, remove_count, locked_task_ids=None):
    locked_task_ids = locked_task_ids or set()
    route_scores = sorted(
        ((plan.route_id, plan.cost_breakdown.total_cost / max(1, len(plan.task_sequence))) for plan in solution.routes),
        key=lambda item: (-item[1], item[0]),
    )
    remove_ids: set[str] = set()
    for route_id, _score in route_scores:
        route = next(route for route in routes if route.route_id == route_id)
        removable = [task_id for task_id in route.task_sequence if task_id not in locked_task_ids]
        remove_ids.update(removable)
        if len(remove_ids) >= remove_count:
            break
    return remove_task_ids(routes, remove_ids)


def _time_conflict_removal(routes, solution, _context, remove_count, locked_task_ids=None):
    locked_task_ids = locked_task_ids or set()
    ranked = []
    for route in solution.routes:
        for stop in route.stops:
            if stop.task_id not in locked_task_ids:
                ranked.append((stop.task_id, stop.wait_min + 2.0 * stop.late_min))
    ranked.sort(key=lambda item: (-item[1], item[0]))
    remove_ids = {task_id for task_id, _score in ranked[:remove_count]}
    return remove_task_ids(routes, remove_ids)


def _shaw_related_removal(routes, _solution, context, remove_count, locked_task_ids=None):
    locked_task_ids = locked_task_ids or set()
    all_tasks = [task_id for route in routes for task_id in route.task_sequence if task_id not in locked_task_ids]
    if not all_tasks:
        return clone_routes(routes), []
    seed = random.choice(all_tasks)
    ranked = sorted(all_tasks, key=lambda task_id: _task_similarity(seed, task_id, context))
    remove_ids = set(ranked[:remove_count])
    return remove_task_ids(routes, remove_ids)


def _worst_removal(routes, solution, context, remove_count, policy_context=None, locked_task_ids=None):
    locked_task_ids = locked_task_ids or set()
    scored = []
    for route in routes:
        base_route_objective = _route_only_objective(route, context, policy_context)
        for task_id in route.task_sequence:
            if task_id in locked_task_ids:
                continue
            candidate_route = route.clone()
            candidate_route.task_sequence = [tid for tid in candidate_route.task_sequence if tid != task_id]
            candidate_objective = (
                _route_only_objective(candidate_route, context, policy_context)
                if candidate_route.task_sequence
                else 0.0
            )
            scored.append((task_id, base_route_objective - candidate_objective))
    scored.sort(key=lambda item: (-item[1], item[0]))
    remove_ids = {task_id for task_id, _score in scored[:remove_count]}
    return remove_task_ids(routes, remove_ids)


def _heavy_customer_repack_removal(routes, _solution, context, remove_count, locked_task_ids=None):
    locked_task_ids = locked_task_ids or set()
    grouped = customer_task_groups(
        [task_id for route in routes for task_id in route.task_sequence if task_id not in locked_task_ids],
        context,
    )
    ranked = sorted(
        grouped.items(),
        key=lambda item: (-sum(context.tasks[task_id].weight for task_id in item[1]), -len(item[1]), item[0]),
    )
    remove_ids: set[str] = set()
    for _customer_id, task_ids in ranked:
        remove_ids.update(task_ids)
        if len(remove_ids) >= remove_count:
            break
    return remove_task_ids(routes, remove_ids)


def _all_insertions_for_task(
    routes: list[RouteDraft],
    task_id: str,
    context: EvalContext,
    policy_context: PolicyContext | None,
    required_piece_ids: set[str] | None = None,
    baseline_solution: StaticSolution | None = None,
    dynamic_context=None,
    config: dict | None = None,
    materialize_limit: int | None = None,
    locked_task_ids: set[str] | None = None,
) -> list[tuple[float, list[RouteDraft]]]:
    candidate_specs: list[tuple[float, tuple]] = []
    route_scores = []
    task = context.tasks[task_id]
    locked_task_ids = locked_task_ids or set()
    max_weight, max_volume = _max_fleet_capacity(context)
    max_route_candidates = int((config or {}).get("solver", {}).get("max_candidate_routes_per_task", 30))
    max_insertions = int((config or {}).get("solver", {}).get("max_candidate_insertions_per_task", 120))
    preserve_frozen_prefix = bool((config or {}).get("dynamic", {}).get("preserve_frozen_prefix", False))
    for route_idx, route in enumerate(routes):
        route_weight, route_volume = _route_load(route, context)
        if route_weight + task.weight > max_weight + 1e-9:
            continue
        if route_volume + task.volume > max_volume + 1e-9:
            continue
        if route.task_sequence:
            last_task = context.tasks[route.task_sequence[-1]]
            last_customer = last_task.customer_id
            proximity_score = context.distance_matrix[last_customer][task.customer_id] + abs(last_task.tw_end_min - task.tw_start_min)
        else:
            proximity_score = context.distance_matrix[0][task.customer_id]
        route_scores.append((proximity_score, route_idx))
    route_scores.sort(key=lambda item: (item[0], item[1]))
    candidate_route_indices = [route_idx for _score, route_idx in route_scores[:max_route_candidates]]

    route_objective_cache: dict[tuple[str, int, tuple[str, ...]], float] = {}

    def route_objective(route: RouteDraft) -> float:
        key = (route.vehicle_type_id, route.departure_min, tuple(route.task_sequence))
        if key not in route_objective_cache:
            route_objective_cache[key] = _route_only_objective(route, context, policy_context)
        return route_objective_cache[key]

    for route_idx in candidate_route_indices:
        route = routes[route_idx]
        base_route_objective = route_objective(route)
        min_position = 0
        if preserve_frozen_prefix:
            locked_positions = [
                idx for idx, existing_task_id in enumerate(route.task_sequence)
                if existing_task_id in locked_task_ids
            ]
            if locked_positions:
                min_position = max(locked_positions) + 1
        for position in range(min_position, len(route.task_sequence) + 1):
            candidate_route = route.clone()
            candidate_route.task_sequence.insert(position, task_id)
            delta = route_objective(candidate_route) - base_route_objective
            candidate_specs.append((delta, ("insert", route_idx, position)))

    for vehicle_type_id in context.vehicles:
        departures = [0]
        if policy_context and policy_context.enabled and vehicle_type_id.startswith("F") and task.is_green:
            departures.append(policy_context.fuel_forbid_before_min)
        for departure in sorted(set(departures)):
            candidate_route = RouteDraft(
                route_id=next_route_id(routes),
                vehicle_type_id=vehicle_type_id,
                departure_min=departure,
                task_sequence=[task_id],
            )
            delta = route_objective(candidate_route)
            candidate_specs.append((delta, ("new_route", vehicle_type_id, departure)))

    candidate_specs.sort(key=lambda item: (item[0], item[1]))
    limit = max_insertions if materialize_limit is None else min(max_insertions, materialize_limit)
    candidates: list[tuple[float, list[RouteDraft]]] = []
    for delta, spec in candidate_specs[:limit]:
        if spec[0] == "insert":
            _kind, route_idx, position = spec
            candidate = clone_routes(routes)
            candidate[route_idx].task_sequence.insert(position, task_id)
        else:
            _kind, vehicle_type_id, departure = spec
            candidate = append_new_route(routes, vehicle_type_id, departure, [task_id])
        candidates.append((delta, candidate))
    return candidates


def _greedy_repair(
    routes: list[RouteDraft],
    removed_tasks: list[str],
    context: EvalContext,
    policy_context: PolicyContext | None,
    required_piece_ids: set[str] | None = None,
    baseline_solution: StaticSolution | None = None,
    dynamic_context=None,
    config: dict | None = None,
    locked_task_ids: set[str] | None = None,
) -> list[RouteDraft]:
    repaired = clone_routes(routes)
    for task_id in removed_tasks:
        insertions = _all_insertions_for_task(
            repaired,
            task_id,
            context,
            policy_context,
            required_piece_ids=required_piece_ids,
            baseline_solution=baseline_solution,
            dynamic_context=dynamic_context,
            config=config,
            materialize_limit=1,
            locked_task_ids=locked_task_ids,
        )
        repaired = insertions[0][1]
    return repaired


def _regret_repair(
    routes: list[RouteDraft],
    removed_tasks: list[str],
    context: EvalContext,
    policy_context: PolicyContext | None,
    regret_k: int,
    required_piece_ids: set[str] | None = None,
    baseline_solution: StaticSolution | None = None,
    dynamic_context=None,
    config: dict | None = None,
    locked_task_ids: set[str] | None = None,
) -> list[RouteDraft]:
    remaining = list(removed_tasks)
    repaired = clone_routes(routes)
    while remaining:
        best_task = None
        best_candidate_routes = None
        best_regret = -math.inf
        for task_id in remaining:
            insertions = _all_insertions_for_task(
                repaired,
                task_id,
                context,
                policy_context,
                required_piece_ids=required_piece_ids,
                baseline_solution=baseline_solution,
                dynamic_context=dynamic_context,
                config=config,
                materialize_limit=regret_k,
                locked_task_ids=locked_task_ids,
            )
            top = [score for score, _candidate in insertions[:regret_k]]
            top += [top[-1]] * max(0, regret_k - len(top))
            regret = sum(top[idx] - top[0] for idx in range(1, len(top)))
            if regret > best_regret:
                best_regret = regret
                best_task = task_id
                best_candidate_routes = insertions[0][1]
        repaired = best_candidate_routes
        remaining.remove(best_task)
    return repaired


def _vehicle_aware_repair(
    routes: list[RouteDraft],
    removed_tasks: list[str],
    context: EvalContext,
    policy_context: PolicyContext | None,
    required_piece_ids: set[str] | None = None,
    baseline_solution: StaticSolution | None = None,
    dynamic_context=None,
    config: dict | None = None,
    locked_task_ids: set[str] | None = None,
) -> list[RouteDraft]:
    repaired = clone_routes(routes)
    for task_id in sorted(removed_tasks, key=lambda tid: (-context.tasks[tid].weight, context.tasks[tid].tw_start_min)):
        insertions = _all_insertions_for_task(
            repaired,
            task_id,
            context,
            policy_context,
            required_piece_ids=required_piece_ids,
            baseline_solution=baseline_solution,
            dynamic_context=dynamic_context,
            config=config,
            materialize_limit=5,
            locked_task_ids=locked_task_ids,
        )
        best_score, best_candidate = insertions[0]
        for score, candidate in insertions[: min(5, len(insertions))]:
            if score < best_score:
                best_score, best_candidate = score, candidate
        repaired = best_candidate
    return repaired


def _split_task_piece_groups(task_id: str, context: EvalContext) -> list[list[str]] | None:
    piece_ids = list(context.tasks[task_id].piece_ids)
    if len(piece_ids) <= 1:
        return None
    piece_ids.sort(key=lambda piece_id: context.pieces[piece_id].weight, reverse=True)
    left: list[str] = []
    right: list[str] = []
    left_weight = 0.0
    right_weight = 0.0
    for piece_id in piece_ids:
        piece_weight = context.pieces[piece_id].weight
        if left_weight <= right_weight:
            left.append(piece_id)
            left_weight += piece_weight
        else:
            right.append(piece_id)
            right_weight += piece_weight
    return [left, right] if left and right else None


def _split_aware_repair(
    routes: list[RouteDraft],
    removed_tasks: list[str],
    context: EvalContext,
    policy_context: PolicyContext | None,
    required_piece_ids: set[str] | None = None,
    baseline_solution: StaticSolution | None = None,
    dynamic_context=None,
    config: dict | None = None,
    locked_task_ids: set[str] | None = None,
) -> list[RouteDraft]:
    repaired = clone_routes(routes)
    for task_id in removed_tasks:
        insertions = _all_insertions_for_task(
            repaired,
            task_id,
            context,
            policy_context,
            required_piece_ids=required_piece_ids,
            baseline_solution=baseline_solution,
            dynamic_context=dynamic_context,
            config=config,
            materialize_limit=1,
            locked_task_ids=locked_task_ids,
        )
        best_score, best_candidate = insertions[0]
        if best_score < 500_000:
            repaired = best_candidate
            continue
        groups = _split_task_piece_groups(task_id, context)
        if groups is None:
            repaired = best_candidate
            continue
        split_task_ids = register_split_tasks(context, task_id, groups)
        repaired = _greedy_repair(
            repaired,
            split_task_ids,
            context,
            policy_context,
            required_piece_ids=required_piece_ids,
            baseline_solution=baseline_solution,
            dynamic_context=dynamic_context,
            config=config,
            locked_task_ids=locked_task_ids,
        )
    return repaired


DESTROY_OPERATORS = {
    "random_removal": _random_removal,
    "worst_removal": _worst_removal,
    "shaw_related_removal": _shaw_related_removal,
    "route_removal": _route_removal,
    "time_window_conflict_removal": _time_conflict_removal,
    "heavy_customer_repack_removal": _heavy_customer_repack_removal,
}

REPAIR_OPERATORS = {
    "greedy_insertion": lambda routes, removed, context, policy_context, **kwargs: _greedy_repair(
        routes, removed, context, policy_context, **kwargs
    ),
    "regret_2_insertion": lambda routes, removed, context, policy_context, **kwargs: _regret_repair(
        routes, removed, context, policy_context, regret_k=2, **kwargs
    ),
    "regret_3_insertion": lambda routes, removed, context, policy_context, **kwargs: _regret_repair(
        routes, removed, context, policy_context, regret_k=3, **kwargs
    ),
    "vehicle_aware_insertion": lambda routes, removed, context, policy_context, **kwargs: _vehicle_aware_repair(
        routes, removed, context, policy_context, **kwargs
    ),
    "split_aware_insertion": lambda routes, removed, context, policy_context, **kwargs: _split_aware_repair(
        routes, removed, context, policy_context, **kwargs
    ),
}


def solve_q1(
    context: EvalContext,
    config: dict,
    policy_context: PolicyContext | None = None,
    solution_id: str = "q1_best",
    initial_routes: list[RouteDraft] | None = None,
    problem: str = "q1",
    required_piece_ids: set[str] | None = None,
    baseline_solution: StaticSolution | None = None,
    dynamic_context=None,
    locked_task_ids: set[str] | None = None,
    enable_local_search: bool = True,
    enable_exact_repair: bool = True,
    time_limit_sec: float | None = None,
) -> StaticSolution:
    locked_task_ids = locked_task_ids or set()
    if required_piece_ids is None:
        required_piece_ids = set(context.pieces.keys())
    if not bool(config.get("solver", {}).get("enable_local_search", True)):
        enable_local_search = False
    if not bool(config.get("solver", {}).get("enable_exact_repair", True)):
        enable_exact_repair = False
    fleet_assignment_mode = str(config.get("solver", {}).get("fleet_assignment_mode", "min_cost_flow"))

    initial_candidates = [clone_routes(initial_routes)] if initial_routes is not None else build_initial_solutions(
        context, config, policy_context=policy_context
    )
    initial_evals = [
        _evaluate_routes(
            candidate,
            context,
            policy_context,
            f"{problem}_initial_{idx}",
            problem=problem,
            required_piece_ids=required_piece_ids,
            baseline_solution=baseline_solution,
            dynamic_context=dynamic_context,
            fleet_assignment_mode=fleet_assignment_mode,
        )
        for idx, candidate in enumerate(initial_candidates)
    ]
    best_initial_idx = min(range(len(initial_candidates)), key=lambda idx: _objective(initial_evals[idx]))
    current_routes = clone_routes(initial_candidates[best_initial_idx])
    current_solution = initial_evals[best_initial_idx]
    best_routes = clone_routes(current_routes)
    best_solution = current_solution
    convergence_history: list[dict[str, float | int | str]] = [
        {
            "iteration": 0,
            "current_objective": float(_objective(current_solution)),
            "best_objective": float(_objective(best_solution)),
            "current_cost": float(current_solution.total_cost),
            "best_cost": float(best_solution.total_cost),
            "route_count": len(best_solution.routes),
            "accepted": 1,
            "destroy": "initial",
            "repair": "initial",
        }
    ]

    destroy_weights = {name: 1.0 for name in DESTROY_OPERATORS}
    repair_weights = {name: 1.0 for name in REPAIR_OPERATORS}
    destroy_scores = defaultdict(float)
    repair_scores = defaultdict(float)
    destroy_usage = Counter()
    repair_usage = Counter()
    temperature = float(config["solver"]["sa_initial_temp"])
    iterations = int(config["solver"]["alns_iterations"])
    completed_iterations = 0
    started_at = time.perf_counter()

    for iteration in range(iterations):
        if time_limit_sec is not None and time.perf_counter() - started_at >= time_limit_sec:
            break
        removable_task_ids = {
            task_id for route in current_routes for task_id in route.task_sequence if task_id not in locked_task_ids
        }
        if not removable_task_ids:
            break
        remove_count = _select_remove_count(current_routes, config, removable_task_ids)
        destroy_name = weighted_choice(destroy_weights)
        repair_name = weighted_choice(repair_weights)
        destroy_usage[destroy_name] += 1
        repair_usage[repair_name] += 1

        destroy_func = DESTROY_OPERATORS[destroy_name]
        if destroy_name == "worst_removal":
            partial_routes, removed_tasks = destroy_func(
                current_routes,
                current_solution,
                context,
                remove_count,
                policy_context,
                locked_task_ids,
            )
        else:
            partial_routes, removed_tasks = destroy_func(
                current_routes,
                current_solution,
                context,
                remove_count,
                locked_task_ids,
            )

        repair_func = REPAIR_OPERATORS[repair_name]
        candidate_routes = repair_func(
            partial_routes,
            removed_tasks,
            context,
            policy_context,
            required_piece_ids=required_piece_ids,
            baseline_solution=baseline_solution,
            dynamic_context=dynamic_context,
            config=config,
            locked_task_ids=locked_task_ids,
        )
        if enable_local_search and (iteration + 1) % int(config["solver"].get("local_search_frequency", 1)) == 0:
            candidate_routes = run_local_search(candidate_routes, context, config, policy_context=policy_context)
        if enable_exact_repair and (iteration + 1) % int(config["solver"].get("exact_repair_frequency", 1)) == 0:
            candidate_routes = exact_repair_small_routes(candidate_routes, context, config, policy_context=policy_context)
        candidate_solution = _evaluate_routes(
            candidate_routes,
            context,
            policy_context,
            f"{problem}_iter_{iteration}",
            problem=problem,
            required_piece_ids=required_piece_ids,
            baseline_solution=baseline_solution,
            dynamic_context=dynamic_context,
            fleet_assignment_mode=fleet_assignment_mode,
        )

        current_objective = _objective(current_solution)
        candidate_objective = _objective(candidate_solution)
        accepted = accept_solution(current_objective, candidate_objective, temperature)
        if accepted:
            current_routes = clone_routes(candidate_routes)
            current_solution = candidate_solution
            destroy_scores[destroy_name] += 3.0 if candidate_objective < current_objective else 1.0
            repair_scores[repair_name] += 3.0 if candidate_objective < current_objective else 1.0

        if candidate_objective < _objective(best_solution):
            best_routes = clone_routes(candidate_routes)
            best_solution = candidate_solution
            destroy_scores[destroy_name] += 8.0
            repair_scores[repair_name] += 8.0

        convergence_history.append(
            {
                "iteration": iteration + 1,
                "current_objective": float(_objective(current_solution)),
                "candidate_objective": float(candidate_objective),
                "best_objective": float(_objective(best_solution)),
                "current_cost": float(current_solution.total_cost),
                "candidate_cost": float(candidate_solution.total_cost),
                "best_cost": float(best_solution.total_cost),
                "route_count": len(best_solution.routes),
                "accepted": int(accepted),
                "destroy": destroy_name,
                "repair": repair_name,
            }
        )

        temperature *= float(config["solver"]["sa_cooling"])
        if (iteration + 1) % int(config["solver"]["weight_update_interval"]) == 0:
            destroy_weights = update_operator_weights(
                destroy_weights,
                destroy_scores,
                destroy_usage,
                float(config["solver"]["weight_reaction"]),
            )
            repair_weights = update_operator_weights(
                repair_weights,
                repair_scores,
                repair_usage,
                float(config["solver"]["weight_reaction"]),
            )
            destroy_scores.clear()
            repair_scores.clear()
            destroy_usage.clear()
            repair_usage.clear()
        completed_iterations = iteration + 1

    best_routes = _enforce_capacity_feasibility(best_routes, context, policy_context)
    best_solution = _evaluate_routes(
        best_routes,
        context,
        policy_context,
        solution_id,
        problem=problem,
        required_piece_ids=required_piece_ids,
        baseline_solution=baseline_solution,
        dynamic_context=dynamic_context,
        fleet_assignment_mode=fleet_assignment_mode,
    )
    best_solution.meta["operator_weights"] = {
        "destroy": destroy_weights,
        "repair": repair_weights,
    }
    best_solution.meta["iterations"] = iterations
    best_solution.meta["completed_iterations"] = completed_iterations
    best_solution.meta["time_limit_sec"] = time_limit_sec
    best_solution.meta["convergence_history"] = convergence_history
    return best_solution
