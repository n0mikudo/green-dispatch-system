from __future__ import annotations

from src.core.enums import EnergyType
from src.core.models import CostBreakdown, TravelResult, VehicleType


def fuel_consumption_per_100km(speed_kmph: float) -> float:
    return 0.0025 * speed_kmph * speed_kmph - 0.2554 * speed_kmph + 31.75


def electric_consumption_per_100km(speed_kmph: float) -> float:
    return 0.0014 * speed_kmph * speed_kmph - 0.12 * speed_kmph + 36.19


def accumulate_arc_costs(
    cost_breakdown: CostBreakdown,
    travel_result: TravelResult,
    vehicle: VehicleType,
    load_weight: float,
    cost_params: dict[str, float],
) -> None:
    for segment in travel_result.segments:
        if vehicle.energy_type == EnergyType.FUEL:
            liters = (
                fuel_consumption_per_100km(segment.speed_kmph)
                * segment.distance_km
                / 100.0
                * (1.0 + 0.40 * load_weight / vehicle.capacity_weight)
            )
            emission = liters * cost_params["fuel_emission_kg_per_liter"]
            cost_breakdown.fuel_cost += liters * cost_params["fuel_price_per_liter"]
        else:
            kwh = (
                electric_consumption_per_100km(segment.speed_kmph)
                * segment.distance_km
                / 100.0
                * (1.0 + 0.35 * load_weight / vehicle.capacity_weight)
            )
            emission = kwh * cost_params["elec_emission_kg_per_kwh"]
            cost_breakdown.electricity_cost += kwh * cost_params["elec_price_per_kwh"]

        cost_breakdown.carbon_cost += emission * cost_params["carbon_price_per_kg"]
        cost_breakdown.total_emission_kg += emission
        cost_breakdown.total_distance_km += segment.distance_km
        cost_breakdown.total_travel_min += segment.duration_min

