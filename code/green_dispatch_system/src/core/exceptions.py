class GreenDispatchError(Exception):
    """Base exception for the project."""


class DataValidationError(GreenDispatchError):
    """Raised when raw or processed data validation fails."""


class InfeasibleRouteError(GreenDispatchError):
    """Raised when a route draft cannot be evaluated as feasible."""


class ConfigurationError(GreenDispatchError):
    """Raised when config contents are invalid."""

