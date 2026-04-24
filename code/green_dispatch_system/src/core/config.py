from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

from .exceptions import ConfigurationError


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_config(path_str: str | Path) -> dict[str, Any]:
    path = Path(path_str)
    if not path.exists():
        raise ConfigurationError(f"Config file not found: {path}")
    if path.suffix.lower() == ".toml":
        config = load_toml(path)
    elif path.suffix.lower() == ".json":
        config = load_json(path)
    else:
        raise ConfigurationError(f"Unsupported config format: {path.suffix}")
    config["_config_path"] = str(path.resolve())
    config["_project_root"] = str(path.resolve().parent.parent)
    return config


def resolve_project_path(config: dict[str, Any], raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    project_root = Path(config["_project_root"])
    return (project_root / path).resolve()


def merge_configs(*configs: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for config in configs:
        merged = _deep_merge(merged, config)
    return merged


def load_config_with_extends(path_str: str | Path) -> dict[str, Any]:
    path = Path(path_str)
    config = load_config(path)
    extends = config.get("extends", {})
    if not extends:
        return config
    base_name = extends.get("base")
    if not base_name:
        return config
    base_path = path.parent / base_name
    base_config = load_config_with_extends(base_path)
    merged = merge_configs(base_config, config)
    merged["_config_path"] = str(path.resolve())
    merged["_project_root"] = str(path.resolve().parent.parent)
    return merged
