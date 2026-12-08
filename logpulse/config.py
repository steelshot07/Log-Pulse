"""config.py - load config/logpulse.yaml and config/topology.yaml (cached)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "logpulse.yaml"
TOPOLOGY_PATH = ROOT / "config" / "topology.yaml"


@lru_cache(maxsize=4)
def _read(path: str) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    return _read(str(path or CONFIG_PATH))


def load_topology(path: str | Path | None = None) -> dict[str, Any]:
    return _read(str(path or TOPOLOGY_PATH))


def window_minutes(cfg: dict[str, Any]) -> int:
    w = str(cfg.get("window", "5m")).strip().lower()
    if w.endswith("h"):
        return int(w[:-1]) * 60
    if w.endswith("m"):
        return int(w[:-1])
    raise ValueError(f"window must look like '5m' or '1h', got {w!r}")
