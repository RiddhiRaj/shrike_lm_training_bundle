from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def resolve_path(config: dict[str, Any], value: str | Path) -> Path:
    """Resolve configured paths from the root of either recipe layout."""
    path = Path(value)
    if path.is_absolute():
        return path
    config_dir = Path(config["_config_path"]).parent
    if config_dir.parent.name == "models" and config_dir.name == config.get("recipe"):
        return config_dir.parent.parent / path
    return config_dir.parent / path


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if config_path.suffix == ".yaml" and config_path.parent.name == "configs" and not config_path.exists():
        recipe_dir = config_path.stem.replace("_", "-")
        relocated = config_path.parent.parent / "models" / recipe_dir / "recipe.yaml"
        if relocated.is_file():
            config_path = relocated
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
