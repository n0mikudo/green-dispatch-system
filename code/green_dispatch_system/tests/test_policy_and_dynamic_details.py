from src.core.enums import EnergyType, EventType, GreenMode, TailSpeedMode
from src.core.models import Customer, DynamicState, Event, EvalContext, PolicyContext, RouteDraft, ShipmentPiece, StaticSolution, Task, VehicleType
from src.eval.route_evaluator import evaluate_route
from src.eval.speed_profile import build_speed_calendar
from src.solver.q2.policy_rules import find_policy_violating_tasks
from src.solver.q3.event_handlers import handle_change_address
from src.solver.q3.state_store import build_dynamic_state


def _green_context() -> EvalContext:
    customer = Customer(1, 1.0, 1.0, 0, 600, True, True, True)
    task = Task("T1", 1, ("P1",), 100.0, 1.0, 0, 600, 20, True)
    piece = ShipmentPiece("P1", 1, 1, 1, 1, 100.0, 1.0, False)
    return EvalContext(
        customers={1: customer},
        tasks={"T1": task},
        pieces={"P1": piece},
        vehicles={"F3000": VehicleType("F3000", EnergyType.FUEL, 3000.0, 15.0, 1, 400.0)},
        distance_matrix={0: {0: 0.0, 1: 10.0}, 1: {0: 10.0, 1: 0.0}},
        speed_calendar=build_speed_calendar(TailSpeedMode.REALISTIC_EVENING),
        cost_params={
            "wait_cost_per_hour": 20.0,
            "late_cost_per_hour": 50.0,
            "fuel_price_per_liter": 7.61,
            "elec_price_per_kwh": 1.64,
            "carbon_price_per_kg": 0.65,
            "fuel_emission_kg_per_liter": 2.547,
            "elec_emission_kg_per_kwh": 0.501,
        },
        top30_green_customers={1},
        node_coords={0: (20.0, 20.0), 1: (1.0, 1.0)},
        road_distance_ratio=1.2,
    )


def test_policy_violation_detection_returns_only_green_tasks():
    context = _green_context()
    policy = PolicyContext(True, GreenMode.STRICT_RADIUS_10, 480, False)
    route = RouteDraft("R1", "F3000", 0, ["T1"])
    plan = evaluate_route(route, context, policy_context=policy)
    solution = StaticSolution("s", "q2", [plan], plan.cost_breakdown.total_cost, plan.cost_breakdown.total_emission_kg, {"F3000": 1}, ["R1"], {})
    assert find_policy_violating_tasks(solution, context, policy) == ["T1"]


def test_change_address_adds_distance_matrix_node():
    context = _green_context()
    route = RouteDraft("R1", "F3000", 0, ["T1"])
    plan = evaluate_route(route, context)
    solution = StaticSolution("s", "q3", [plan], plan.cost_breakdown.total_cost, plan.cost_breakdown.total_emission_kg, {"F3000": 1}, ["R1"], {})
    state: DynamicState = build_dynamic_state(solution, context, 0)
    event = Event("E1", EventType.CHANGE_ADDRESS, 60, {"task_id": "T1", "new_x": 6.0, "new_y": 4.0})
    handle_change_address(event, context, state)
    new_node = context.tasks["T1"].customer_id
    assert new_node in context.distance_matrix
    assert context.distance_matrix[new_node][0] > 0.0
    assert context.distance_matrix[0][new_node] == context.distance_matrix[new_node][0]
