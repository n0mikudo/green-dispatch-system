from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .enums import EnergyType, EventType, GreenMode, PieceStatus, TailSpeedMode, TaskStatus


@dataclass(slots=True)
class Customer:
    customer_id: int
    x: float
    y: float
    tw_start_min: int
    tw_end_min: int
    is_green_strict: bool
    is_green_top30: bool
    has_order: bool


@dataclass(slots=True)
class OrderClean:
    raw_order_id: int
    customer_id: int
    weight: float
    volume: float
    weight_imputed: bool
    volume_imputed: bool
    imputation_rule: str


@dataclass(slots=True)
class ShipmentPiece:
    piece_id: str
    raw_order_id: int
    customer_id: int
    piece_index: int
    piece_count: int
    weight: float
    volume: float
    oversize_split: bool


@dataclass(slots=True)
class Task:
    task_id: str
    customer_id: int
    piece_ids: tuple[str, ...]
    weight: float
    volume: float
    tw_start_min: int
    tw_end_min: int
    service_min: int
    is_green: bool
    source: str = "base"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["piece_ids"] = list(self.piece_ids)
        return data


@dataclass(slots=True)
class VehicleType:
    type_id: str
    energy_type: EnergyType
    capacity_weight: float
    capacity_volume: float
    fleet_size: int
    fixed_cost: float


@dataclass(slots=True)
class TravelSegment:
    period_start_min: float
    period_end_min: float
    speed_kmph: float
    distance_km: float
    duration_min: float


@dataclass(slots=True)
class TravelResult:
    arrival_min: float
    total_travel_min: float
    total_distance_km: float
    segments: tuple[TravelSegment, ...]


@dataclass(slots=True)
class RouteStop:
    task_id: str
    customer_id: int
    arrival_min: float
    service_start_min: float
    depart_min: float
    wait_min: float
    late_min: float
    load_before_weight: float
    load_after_weight: float
    load_before_volume: float
    load_after_volume: float


@dataclass(slots=True)
class CostBreakdown:
    fixed_cost: float = 0.0
    fuel_cost: float = 0.0
    electricity_cost: float = 0.0
    carbon_cost: float = 0.0
    wait_cost: float = 0.0
    late_cost: float = 0.0
    total_emission_kg: float = 0.0
    total_distance_km: float = 0.0
    total_travel_min: float = 0.0
    total_cost: float = 0.0

    def refresh_total(self) -> None:
        self.total_cost = (
            self.fixed_cost
            + self.fuel_cost
            + self.electricity_cost
            + self.carbon_cost
            + self.wait_cost
            + self.late_cost
        )

    def to_dict(self) -> dict[str, float]:
        self.refresh_total()
        return asdict(self)


@dataclass(slots=True)
class RouteDraft:
    route_id: str
    vehicle_type_id: str
    departure_min: int
    task_sequence: list[str] = field(default_factory=list)

    def clone(self) -> "RouteDraft":
        return RouteDraft(
            route_id=self.route_id,
            vehicle_type_id=self.vehicle_type_id,
            departure_min=self.departure_min,
            task_sequence=list(self.task_sequence),
        )


@dataclass(slots=True)
class RoutePlan:
    route_id: str
    vehicle_type_id: str
    departure_min: int
    return_min: float
    task_sequence: list[str]
    stops: list[RouteStop]
    cost_breakdown: CostBreakdown
    feasible: bool
    violation_codes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route_id,
            "vehicle_type_id": self.vehicle_type_id,
            "departure_min": self.departure_min,
            "return_min": self.return_min,
            "task_sequence": list(self.task_sequence),
            "stops": [asdict(stop) for stop in self.stops],
            "cost_breakdown": self.cost_breakdown.to_dict(),
            "feasible": self.feasible,
            "violation_codes": list(self.violation_codes),
        }


@dataclass(slots=True)
class StaticSolution:
    solution_id: str
    problem: str
    routes: list[RoutePlan]
    total_cost: float
    total_emission: float
    used_vehicle_count: dict[str, int]
    route_ids: list[str]
    meta: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "solution_id": self.solution_id,
            "problem": self.problem,
            "total_cost": self.total_cost,
            "total_emission": self.total_emission,
            "used_vehicle_count": dict(self.used_vehicle_count),
            "route_ids": list(self.route_ids),
            "routes": [route.to_dict() for route in self.routes],
            "meta": dict(self.meta),
        }


@dataclass(slots=True)
class PolicyContext:
    enabled: bool
    green_mode: GreenMode
    fuel_forbid_before_min: int = 480
    use_arc_crossing_sensitivity: bool = False


@dataclass(slots=True)
class DynamicContext:
    enabled: bool
    freeze_horizon_min: int
    committed_eta_threshold_min: int
    stability_weight: float
    eta_change_weight: float = 0.0
    new_vehicle_weight: float = 0.0


@dataclass(slots=True)
class SpeedPeriod:
    start_min: int
    end_min: int
    mean_speed_kmph: float
    std_speed_kmph: float


@dataclass(slots=True)
class SpeedCalendar:
    periods: list[SpeedPeriod]
    tail_mode: TailSpeedMode


@dataclass(slots=True)
class Event:
    event_id: str
    event_type: EventType
    event_time_min: int
    payload: dict[str, Any]


@dataclass(slots=True)
class VehicleRuntimeState:
    vehicle_id: str
    vehicle_type_id: str
    current_time_min: int
    current_node_id: int | None
    current_arc: tuple[int, int] | None
    remaining_capacity_weight: float
    remaining_capacity_volume: float
    onboard_piece_ids: list[str]
    committed_next_task_id: str | None
    remaining_route_task_ids: list[str]


@dataclass(slots=True)
class DynamicState:
    current_time_min: int
    active_solution: StaticSolution
    vehicle_states: dict[str, VehicleRuntimeState]
    piece_states: dict[str, PieceStatus]
    task_states: dict[str, TaskStatus]
    frozen_task_ids: set[str]
    event_log: list[Event] = field(default_factory=list)


@dataclass(slots=True)
class EvalContext:
    customers: dict[int, Customer]
    tasks: dict[str, Task]
    pieces: dict[str, ShipmentPiece]
    vehicles: dict[str, VehicleType]
    distance_matrix: dict[int, dict[int, float]]
    speed_calendar: SpeedCalendar
    cost_params: dict[str, float]
    top30_green_customers: set[int]
    node_coords: dict[int, tuple[float, float]]
    road_distance_ratio: float
