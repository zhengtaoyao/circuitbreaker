from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping
import yaml
from omegaconf import OmegaConf, DictConfig


def load_config(path: str | Path) -> DictConfig:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    return OmegaConf.create(raw)


def merge_configs(*cfgs: Mapping[str, Any] | DictConfig) -> DictConfig:
    base = OmegaConf.create({})
    for c in cfgs:
        if c is None:
            continue
        if not isinstance(c, DictConfig):
            c = OmegaConf.create(dict(c))
        base = OmegaConf.merge(base, c)
    return base
