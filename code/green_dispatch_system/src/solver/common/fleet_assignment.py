from __future__ import annotations

import heapq
from dataclasses import dataclass

from src.core.models import EvalContext, PolicyContext, RouteDraft, RoutePlan
from src.eval.route_evaluator import evaluate_route


@dataclass(slots=True)
class FleetAssignmentResult:
    feasible: bool
    assigned_routes: list[RouteDraft]
    route_plans: list[RoutePlan]
    total_cost: float
    assignment_map: dict[str, str]
    unassigned_route_ids: list[str]


@dataclass(slots=True)
class _Edge:
    to_node: int
    rev_index: int
    capacity: int
    cost: int


def _add_edge(graph: list[list[_Edge]], from_node: int, to_node: int, capacity: int, cost: int) -> None:
    graph[from_node].append(_Edge(to_node=to_node, rev_index=len(graph[to_node]), capacity=capacity, cost=cost))
    graph[to_node].append(_Edge(to_node=from_node, rev_index=len(graph[from_node]) - 1, capacity=0, cost=-cost))


def _min_cost_max_flow(graph: list[list[_Edge]], source: int, sink: int, target_flow: int) -> tuple[int, int]:
    node_count = len(graph)
    flow = 0
    cost = 0
    potential = [0] * node_count

    while flow < target_flow:
        dist = [10**30] * node_count
        parent_node = [-1] * node_count
        parent_edge = [-1] * node_count
        dist[source] = 0
        heap: list[tuple[int, int]] = [(0, source)]

        while heap:
            current_dist, node = heapq.heappop(heap)
            if current_dist != dist[node]:
                continue
            for edge_index, edge in enumerate(graph[node]):
                if edge.capacity <= 0:
                    continue
                next_cost = current_dist + edge.cost + potential[node] - potential[edge.to_node]
                if next_cost < dist[edge.to_node]:
                    dist[edge.to_node] = next_cost
                    parent_node[edge.to_node] = node
                    parent_edge[edge.to_node] = edge_index
                    heapq.heappush(heap, (next_cost, edge.to_node))

        if dist[sink] == 10**30:
            break

        for node in range(node_count):
            if dist[node] < 10**30:
                potential[node] += dist[node]

        add_flow = target_flow - flow
        node = sink
        while node != source:
            prev = parent_node[node]
            edge = graph[prev][parent_edge[node]]
            add_flow = min(add_flow, edge.capacity)
            node = prev

        node = sink
        while node != source:
            prev = parent_node[node]
            edge_index = parent_edge[node]
            edge = graph[prev][edge_index]
            edge.capacity -= add_flow
            reverse_edge = graph[node][edge.rev_index]
            reverse_edge.capacity += add_flow
            node = prev

        flow += add_flow
        cost += add_flow * potential[sink]

    return flow, cost


def assign_routes_to_fleet(
    routes: list[RouteDraft],
    context: EvalContext,
    policy_context: PolicyContext | None,
    cost_scale: int = 1000,
) -> FleetAssignmentResult:
    active_routes = [route.clone() for route in routes if route.task_sequence]
    if not active_routes:
        return FleetAssignmentResult(
            feasible=True,
            assigned_routes=[],
            route_plans=[],
            total_cost=0.0,
            assignment_map={},
            unassigned_route_ids=[],
        )

    if len(active_routes) > sum(vehicle.fleet_size for vehicle in context.vehicles.values()):
        return FleetAssignmentResult(
            feasible=False,
            assigned_routes=[],
            route_plans=[],
            total_cost=float("inf"),
            assignment_map={},
            unassigned_route_ids=[route.route_id for route in active_routes],
        )

    route_options: dict[str, dict[str, RoutePlan]] = {}
    for route in active_routes:
        route_options[route.route_id] = {}
        for vehicle_type_id in context.vehicles:
            candidate = route.clone()
            candidate.vehicle_type_id = vehicle_type_id
            route_plan = evaluate_route(candidate, context, policy_context=policy_context)
            if route_plan.violation_codes:
                continue
            route_options[route.route_id][vehicle_type_id] = route_plan

    if any(not options for options in route_options.values()):
        return FleetAssignmentResult(
            feasible=False,
            assigned_routes=[],
            route_plans=[],
            total_cost=float("inf"),
            assignment_map={},
            unassigned_route_ids=[route_id for route_id, options in route_options.items() if not options],
        )

    route_count = len(active_routes)
    vehicle_type_ids = list(context.vehicles.keys())
    source = 0
    type_offset = 1
    route_offset = type_offset + len(vehicle_type_ids)
    sink = route_offset + route_count
    graph: list[list[_Edge]] = [[] for _ in range(sink + 1)]

    type_node_map = {vehicle_type_id: type_offset + idx for idx, vehicle_type_id in enumerate(vehicle_type_ids)}
    route_node_map = {route.route_id: route_offset + idx for idx, route in enumerate(active_routes)}

    for vehicle_type_id in vehicle_type_ids:
        _add_edge(graph, source, type_node_map[vehicle_type_id], context.vehicles[vehicle_type_id].fleet_size, 0)

    for route in active_routes:
        route_id = route.route_id
        route_node = route_node_map[route_id]
        _add_edge(graph, route_node, sink, 1, 0)
        for vehicle_type_id, route_plan in route_options[route_id].items():
            scaled_cost = int(round(route_plan.cost_breakdown.total_cost * cost_scale))
            _add_edge(graph, type_node_map[vehicle_type_id], route_node, 1, scaled_cost)

    flow, total_scaled_cost = _min_cost_max_flow(graph, source, sink, route_count)
    if flow != route_count:
        assigned_route_ids = set()
        for route in active_routes:
            route_node = route_node_map[route.route_id]
            for edge in graph[route_node]:
                if edge.to_node != sink and edge.capacity > 0:
                    assigned_route_ids.add(route.route_id)
        unassigned = [route.route_id for route in active_routes if route.route_id not in assigned_route_ids]
        return FleetAssignmentResult(
            feasible=False,
            assigned_routes=[],
            route_plans=[],
            total_cost=float("inf"),
            assignment_map={},
            unassigned_route_ids=unassigned,
        )

    assignment_map: dict[str, str] = {}
    route_plans: list[RoutePlan] = []
    assigned_routes: list[RouteDraft] = []
    for route in active_routes:
        route_node = route_node_map[route.route_id]
        assigned_vehicle_type = None
        for vehicle_type_id in vehicle_type_ids:
            type_node = type_node_map[vehicle_type_id]
            for edge in graph[route_node]:
                if edge.to_node == type_node and edge.capacity > 0:
                    assigned_vehicle_type = vehicle_type_id
                    break
            if assigned_vehicle_type is not None:
                break
        if assigned_vehicle_type is None:
            for vehicle_type_id in vehicle_type_ids:
                type_node = type_node_map[vehicle_type_id]
                for edge in graph[type_node]:
                    if edge.to_node == route_node and edge.capacity == 0:
                        assigned_vehicle_type = vehicle_type_id
                        break
                if assigned_vehicle_type is not None:
                    break
        if assigned_vehicle_type is None:
            return FleetAssignmentResult(
                feasible=False,
                assigned_routes=[],
                route_plans=[],
                total_cost=float("inf"),
                assignment_map={},
                unassigned_route_ids=[route.route_id],
            )
        assignment_map[route.route_id] = assigned_vehicle_type
        assigned_route = route.clone()
        assigned_route.vehicle_type_id = assigned_vehicle_type
        route_plan = route_options[route.route_id][assigned_vehicle_type]
        assigned_routes.append(assigned_route)
        route_plans.append(route_plan)

    route_plans.sort(key=lambda plan: plan.route_id)
    assigned_routes.sort(key=lambda draft: draft.route_id)
    return FleetAssignmentResult(
        feasible=True,
        assigned_routes=assigned_routes,
        route_plans=route_plans,
        total_cost=total_scaled_cost / cost_scale,
        assignment_map=assignment_map,
        unassigned_route_ids=[],
    )


def greedy_assign_routes_to_fleet(
    routes: list[RouteDraft],
    context: EvalContext,
    policy_context: PolicyContext | None,
) -> FleetAssignmentResult:
    active_routes = [route.clone() for route in routes if route.task_sequence]
    if not active_routes:
        return FleetAssignmentResult(True, [], [], 0.0, {}, [])

    used_counts = {vehicle_type_id: 0 for vehicle_type_id in context.vehicles}
    assigned_routes: list[RouteDraft] = []
    route_plans: list[RoutePlan] = []
    assignment_map: dict[str, str] = {}
    unassigned: list[str] = []

    ranked_routes = sorted(active_routes, key=lambda route: (-len(route.task_sequence), route.route_id))
    for route in ranked_routes:
        options: list[tuple[float, str, RoutePlan]] = []
        for vehicle_type_id in sorted(context.vehicles):
            vehicle = context.vehicles[vehicle_type_id]
            if used_counts[vehicle_type_id] >= vehicle.fleet_size:
                continue
            candidate = route.clone()
            candidate.vehicle_type_id = vehicle_type_id
            route_plan = evaluate_route(candidate, context, policy_context=policy_context)
            if route_plan.violation_codes:
                continue
            options.append((route_plan.cost_breakdown.total_cost, vehicle_type_id, route_plan))
        if not options:
            unassigned.append(route.route_id)
            continue
        _cost, vehicle_type_id, route_plan = min(options, key=lambda item: (item[0], item[1]))
        assigned_route = route.clone()
        assigned_route.vehicle_type_id = vehicle_type_id
        used_counts[vehicle_type_id] += 1
        assignment_map[route.route_id] = vehicle_type_id
        assigned_routes.append(assigned_route)
        route_plans.append(route_plan)

    if unassigned:
        return FleetAssignmentResult(False, [], [], float("inf"), {}, unassigned)

    assigned_routes.sort(key=lambda draft: draft.route_id)
    route_plans.sort(key=lambda plan: plan.route_id)
    return FleetAssignmentResult(
        feasible=True,
        assigned_routes=assigned_routes,
        route_plans=route_plans,
        total_cost=sum(plan.cost_breakdown.total_cost for plan in route_plans),
        assignment_map=assignment_map,
        unassigned_route_ids=[],
    )
