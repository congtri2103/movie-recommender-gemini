"""Load the shared experiment configuration."""

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read a YAML config (defaults to project/configs/default.yaml)."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a mapping: {config_path}")
    return config


def model_params(config: dict[str, Any], name: str) -> dict[str, Any]:
    """Return the fixed hyperparameters for one model (empty dict if none)."""
    models = config.get("models") or {}
    if name not in models:
        raise KeyError(f"Model '{name}' is not listed in the config; known: {sorted(models)}")
    return dict(models[name] or {})
