from src.core.enums import EnergyType, TailSpeedMode
from src.core.models import Customer, EvalContext, RouteDraft, ShipmentPiece, Task, VehicleType
from src.eval.speed_profile import build_speed_calendar
from src.solver.q1.alns_q1 import _all_insertions_for_task
from src.solver.q1.local_search_q1 import merge_routes, relocate_and_swap


def _small_context() -> EvalContext:
    customers = {
        1: Customer(1, 0.0, 0.0, 0, 600, False, False, True),
        2: Customer(2, 1.0, 0.0, 0, 600, False, False, True),
        3: Customer(3, 2.0, 0.0, 0, 600, False, False, True),
    }
    tasks = {
        "T1": Task("T1", 1, ("P1",), 100.0, 1.0, 0, 600, 0, False),
        "T2": Task("T2", 2, ("P2",), 100.0, 1.0, 0, 600, 0, False),
        "T3": Task("T3", 3, ("P3",), 100.0, 1.0, 0, 600, 0, False),
    }
    pieces = {
        "P1": ShipmentPiece("P1", 1, 1, 1, 1, 100.0, 1.0, False),
        "P2": ShipmentPiece("P2", 2, 2, 1, 1, 100.0, 1.0, False),
        "P3": ShipmentPiece("P3", 3, 3, 1, 1, 100.0, 1.0, False),
    }
    distances = {
        0: {0: 0.0, 1: 10.0, 2: 50.0, 3: 10.0},
        1: {0: 10.0, 1: 0.0, 2: 1.0, 3: 10.0},
        2: {0: 50.0, 1: 1.0, 2: 0.0, 3: 1.0},
        3: {0: 10.0, 1: 10.0, 2: 100.0, 3: 0.0},
    }
    return EvalContext(
        customers=customers,
        tasks=tasks,
        pieces=pieces,
        vehicles={"F3000": VehicleType("F3000", EnergyType.FUEL, 3000.0, 15.0, 2, 400.0)},
        distance_matrix=distances,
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
        node_coords={0: (0.0, 0.0), 1: (0.0, 0.0), 2: (1.0, 0.0), 3: (2.0, 0.0)},
        road_distance_ratio=1.0,
    )


def test_any_position_insertion_can_beat_tail_append():
    context = _small_context()
    routes = [RouteDraft("R1", "F3000", 60, ["T1", "T3"])]
    insertions = _all_insertions_for_task(routes, "T2", context, None)
    assert insertions[0][1][0].task_sequence == ["T1", "T2", "T3"]


def test_route_merge_can_reduce_route_count():
    context = _small_context()
    routes = [
        RouteDraft("R1", "F3000", 60, ["T1"]),
        RouteDraft("R2", "F3000", 60, ["T2"]),
    ]
    merged = merge_routes(routes, context)
    assert len(merged) == 1
    assert sorted(merged[0].task_sequence) == ["T1", "T2"]


def test_relocate_restarts_after_route_removal():
    context = _small_context()
    routes = [
        RouteDraft("R1", "F3000", 60, ["T1"]),
        RouteDraft("R2", "F3000", 60, ["T3"]),
        RouteDraft("R3", "F3000", 60, ["T2"]),
    ]
    relocated = relocate_and_swap(routes, context)
    assert sorted(task for route in relocated for task in route.task_sequence) == ["T1", "T2", "T3"]
