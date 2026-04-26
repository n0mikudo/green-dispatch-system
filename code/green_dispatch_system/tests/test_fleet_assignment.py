from src.core.enums import EnergyType, TailSpeedMode
from src.core.models import Customer, EvalContext, ShipmentPiece, Task, VehicleType
from src.core.models import RouteDraft
from src.eval.speed_profile import build_speed_calendar
from src.solver.common.fleet_assignment import assign_routes_to_fleet


def test_exact_fleet_assignment_respects_type_counts_and_costs():
    context = EvalContext(
        customers={
            1: Customer(1, 0.0, 0.0, 60, 120, False, False, True),
            2: Customer(2, 1.0, 1.0, 60, 120, False, False, True),
        },
        tasks={
            "T1": Task("T1", 1, ("P1",), 1400.0, 5.0, 60, 120, 20, False),
            "T2": Task("T2", 2, ("P2",), 900.0, 4.0, 60, 120, 20, False),
        },
        pieces={
            "P1": ShipmentPiece("P1", 1, 1, 1, 1, 1400.0, 5.0, False),
            "P2": ShipmentPiece("P2", 2, 2, 1, 1, 900.0, 4.0, False),
        },
        vehicles={
            "F3000": VehicleType("F3000", EnergyType.FUEL, 3000.0, 13.5, 1, 400.0),
            "F1500": VehicleType("F1500", EnergyType.FUEL, 1500.0, 10.8, 1, 400.0),
        },
        distance_matrix={
            0: {0: 0.0, 1: 10.0, 2: 10.0},
            1: {0: 10.0, 1: 0.0, 2: 5.0},
            2: {0: 10.0, 1: 5.0, 2: 0.0},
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
        top30_green_customers=set(),
        node_coords={0: (20.0, 20.0), 1: (0.0, 0.0), 2: (1.0, 1.0)},
        road_distance_ratio=1.2,
    )
    routes = [
        RouteDraft("R1", "F3000", 0, ["T1"]),
        RouteDraft("R2", "F3000", 0, ["T2"]),
    ]
    result = assign_routes_to_fleet(routes, context, None)
    assert result.feasible
    assert set(result.assignment_map.values()) == {"F1500", "F3000"}
    assert len(result.assignment_map) == 2
