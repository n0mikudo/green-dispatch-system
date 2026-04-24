from pathlib import Path

from src.core.config import load_config_with_extends
from src.data.preprocess import run_preprocess


def test_preprocess_outputs():
    config = load_config_with_extends(Path("configs/base.toml"))
    summary = run_preprocess(config)
    assert summary.metrics["virtual_task_count"] == 149
    assert summary.metrics["missing_weight_count"] == 14
    assert summary.metrics["missing_volume_count"] == 16

