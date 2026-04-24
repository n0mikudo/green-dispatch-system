from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class PreprocessSummary:
    metrics: dict[str, Any]
    files: dict[str, str]


@dataclass(slots=True)
class SolverRunSummary:
    problem: str
    best_solution_path: str
    route_table_path: str
    stop_table_path: str
    cost_breakdown_path: str
    summary_metrics_path: str
    run_meta_path: str
    feasibility_report_path: str
