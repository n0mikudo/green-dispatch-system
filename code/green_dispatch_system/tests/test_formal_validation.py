from pathlib import Path

from src.core.config import load_config_with_extends
from src.experiment.formal_run import apply_run_profile
from src.io.validation import validate_results


def test_formal_profile_smoke_overrides_budget():
    config = load_config_with_extends(Path("configs/base.toml"))
    profiled = apply_run_profile(config, "smoke")
    assert profiled["solver"]["alns_iterations"] == 0
    assert profiled["experiment"]["random_seeds"] == [11]


def test_validate_existing_outputs_report_shape():
    config = load_config_with_extends(Path("configs/base.toml"))
    report = validate_results(config, write_report=False)
    assert "checks" in report
    assert report["passed_count"] + report["failed_count"] == len(report["checks"])
