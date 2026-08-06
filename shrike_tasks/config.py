from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def resolve_path(config: dict[str, Any], value: str | Path) -> Path:
    """Resolve a recipe path relative to the repository containing configs/."""
    path = Path(value)
    if path.is_absolute():
        return path
    return Path(config["_config_path"]).parent.parent / path


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")
    recipe = config.get("recipe")
    if not isinstance(recipe, str) or not recipe:
        raise ValueError(f"Configuration is missing a non-empty 'recipe': {config_path}")
    config["_config_path"] = str(config_path.resolve())
    return config


def mapping_to_argv(values: dict[str, Any]) -> list[str]:
    """Convert a config mapping to conventional argparse flags."""
    argv: list[str] = []
    for key, value in values.items():
        if value is None or value is False:
            continue
        flag = "--" + key.replace("_", "-")
        if value is True:
            argv.append(flag)
        elif isinstance(value, list):
            for item in value:
                argv.extend((flag, str(item)))
        else:
            argv.extend((flag, str(value)))
    return argv
