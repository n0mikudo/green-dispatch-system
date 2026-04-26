from src.core.enums import EnergyType, TailSpeedMode
from src.core.models import Customer, EvalContext, ShipmentPiece, SpeedCalendar, Task, VehicleType
from src.eval.energy_cost import electric_consumption_per_100km
from src.eval.route_evaluator import evaluate_route
from src.eval.speed_profile import build_speed_calendar
from src.core.models import RouteDraft


def test_route_evaluator_basic():
    context = EvalContext(
        customers={
            1: Customer(1, 0.0, 0.0, 60, 120, True, True, True),
        },
        tasks={
            "T1": Task("T1", 1, ("P1",), 100.0, 0.5, 60, 120, 20, True),
        },
        pieces={
            "P1": ShipmentPiece("P1", 1, 1, 1, 1, 100.0, 0.5, False),
        },
        vehicles={
            "E3000": VehicleType("E3000", EnergyType.ELECTRIC, 3000.0, 15.0, 10, 400.0),
        },
        distance_matrix={
            0: {0: 0.0, 1: 10.0},
            1: {0: 10.0, 1: 0.0},
        },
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
        node_coords={0: (20.0, 20.0), 1: (0.0, 0.0)},
        road_distance_ratio=1.2,
    )
    route = RouteDraft("R1", "E3000", 0, ["T1"])
    plan = evaluate_route(route, context)
    assert plan.feasible
    assert plan.cost_breakdown.total_cost > 0.0
    assert len(plan.stops) == 1


def test_electric_consumption_matches_problem_statement():
    speed = 55.3
    expected = 0.0014 * speed * speed - 0.12 * speed + 36.19
    assert abs(electric_consumption_per_100km(speed) - expected) < 1e-9
    assert electric_consumption_per_100km(42.86) < electric_consumption_per_100km(35.0)
