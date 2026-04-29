"""
configs/config_loader.py
========================
Utility load YAML configs và merge thành config object.
"""

import yaml
from pathlib import Path
from typing import Dict, Union


# ============================================================
# CONFIG NODE — dot-access dict
# ============================================================

class ConfigNode(dict):
    def __init__(self, data: Dict = None):
        super().__init__()
        if data:
            for key, value in data.items():
                self[key] = self._wrap(value)

    def _wrap(self, value):
        if isinstance(value, dict):
            return ConfigNode(value)
        elif isinstance(value, list):
            return [self._wrap(v) for v in value]
        return value

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"Config has no key: '{key}'")

    def __setattr__(self, key, value):
        self[key] = value


# ============================================================
# YAML LOADER
# ============================================================

def load_yaml(path: Union[str, Path]) -> dict:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        return {}

    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be dict, got {type(data)}")

    return data


# ============================================================
# MAIN CONFIG CLASS (FIX CHO TRAINER)
# ============================================================

class Config:
    """
    Wrapper class để trainer gọi:
        cfg = Config("configs/train.yaml").cfg
    """

    def __init__(self, yaml_path: str):
        data = load_yaml(yaml_path)
        self.cfg = ConfigNode(data)


# ============================================================
# OPTIONAL: direct loader (cho future use)
# ============================================================

def load_config(yaml_path: str) -> ConfigNode:
    return ConfigNode(load_yaml(yaml_path))


# ============================================================
# COMPATIBILITY ALIAS (KHÔNG ĐƯỢC XÓA)
# ============================================================

Config = Config