from __future__ import annotations

from enum import Enum


class EnergyType(str, Enum):
    FUEL = "fuel"
    ELECTRIC = "electric"


class GreenMode(str, Enum):
    STRICT_RADIUS_10 = "strict_radius_10"
    NEAREST_30 = "nearest_30"


class TailSpeedMode(str, Enum):
    REALISTIC_EVENING = "realistic_evening"
    NORMAL_AFTER_17 = "normal_after_17"
    SMOOTH_AFTER_17 = "smooth_after_17"
    CONGESTED_AFTER_17 = "congested_after_17"


class PieceStatus(str, Enum):
    DELIVERED = "delivered"
    ONBOARD_NOT_DELIVERED = "onboard_not_delivered"
    ASSIGNED_NOT_LOADED = "assigned_not_loaded"
    UNASSIGNED = "unassigned"
    CANCELED = "canceled"


class TaskStatus(str, Enum):
    COMPLETED = "completed"
    IN_SERVICE = "in_service"
    COMMITTED = "committed"
    ADJUSTABLE = "adjustable"
    REMOVED = "removed"


class EventType(str, Enum):
    CANCEL_ORDER = "cancel_order"
    ADD_ORDER = "add_order"
    CHANGE_ADDRESS = "change_address"
    CHANGE_TIME_WINDOW = "change_time_window"
