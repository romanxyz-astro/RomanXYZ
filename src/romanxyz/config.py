"""YAML configuration loading with deep merge."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"

#: Keys whose values are paths, resolved relative to the YAML file that sets them.
PATH_KEYS = {"input_roots", "output_root", "conf_dir", "file", "reference_catalog", "model_path", "directory", "offsets_file",
             "weights", "restricted_root", "photz_catalog", "photz_pz", "crds_path", "targets",
             "direct_catalog", "direct_catalog_truth"}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _resolve_paths(node, base: Path):
    if isinstance(node, dict):
        return {k: (_resolve_value(v, base) if k in PATH_KEYS else _resolve_paths(v, base)) for k, v in node.items()}
    return node


def _resolve_value(value, base: Path):
    if value is None or value == "truth":
        return value
    if isinstance(value, list):
        return [_resolve_value(v, base) for v in value]
    path = Path(str(value)).expanduser()
    return str(path if path.is_absolute() else (base / path).resolve())


def load_config(*paths) -> dict:
    config: dict = {}
    for path in [DEFAULT_CONFIG, *[p for p in paths if p]]:
        path = Path(path)
        data = yaml.safe_load(path.read_text()) or {}
        config = deep_merge(config, _resolve_paths(data, path.parent.resolve()))
    return config
