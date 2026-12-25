# -*- coding: utf-8 -*-
"""YAML configuration loader with inheritance, dot-override, and cross-platform pathlib support."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union

import yaml


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge two dictionaries without mutating inputs."""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def _parse_scalar(raw: str) -> Any:
    """Parse CLI string override values via YAML safe loader."""
    return yaml.safe_load(raw)


def apply_dot_overrides(cfg: Dict[str, Any], overrides: Iterable[str]) -> Dict[str, Any]:
    """Apply CLI dot-notation overrides like 'model.adapter.rank=16'."""
    out = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}': expected 'key.path=value'.")
        key_path, raw_val = item.split("=", 1)
        keys = [k.strip() for k in key_path.split(".") if k.strip()]
        if not keys:
            raise ValueError(f"Empty key path in override '{item}'.")
        cursor = out
        for k in keys[:-1]:
            if k not in cursor or not isinstance(cursor[k], dict):
                cursor[k] = {}
            cursor = cursor[k]
        cursor[keys[-1]] = _parse_scalar(raw_val.strip())
    return out


def _load_yaml_recursive(path: Path) -> Dict[str, Any]:
    """Load a YAML file and recursively resolve optional '_base_' inheritance."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Config file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Top-level YAML config must be a mapping: {resolved}")

    bases = data.pop("_base_", None)
    merged: Dict[str, Any] = {}
    if bases is not None:
        if isinstance(bases, (str, Path)):
            bases = [bases]
        for b in bases:
            base_path = (resolved.parent / Path(b)).resolve()
            merged = deep_merge(merged, _load_yaml_recursive(base_path))
    return deep_merge(merged, data)


def load_config(
    config_path: Union[str, Path],
    overrides: Optional[Iterable[str]] = None,
    data_root: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load YAML config with base inheritance and optional CLI overrides."""
    cfg = _load_yaml_recursive(Path(config_path))
    if overrides:
        cfg = apply_dot_overrides(cfg, overrides)
    if data_root is not None:
        cfg.setdefault("data", {})
        cfg["data"]["root"] = Path(data_root).as_posix()
    if output_dir is not None:
        cfg.setdefault("experiment", {})
        cfg["experiment"]["output_dir"] = Path(output_dir).as_posix()
    return cfg


def resolve_path(path_like: Union[str, Path], base_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolve a path cross-platform using pathlib without OS-specific separators."""
    p = Path(path_like)
    if not p.is_absolute() and base_dir is not None:
        p = Path(base_dir) / p
    return p.resolve()


def save_resolved_config(cfg: Dict[str, Any], save_path: Union[str, Path]) -> Path:
    """Save a resolved YAML config snapshot to disk."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return out
