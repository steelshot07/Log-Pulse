"""node.py - wraps the CorrelationAgent as a LogPulse pipeline node (runs after the anomaly agent)."""

from __future__ import annotations

from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Any

from logpulse.anomaly.foundation import load_splits
from logpulse.config import load_config
from logpulse.correlation.correlation_agent import CorrelationAgent, CorrelationConfig
from logpulse.state import LogPulseState


def run_correlation(state: LogPulseState, **overrides: Any) -> dict[str, Any]:
    for k in ("windows_parquet_path", "anomaly_input_path"):
        if not state.get(k):
            raise KeyError(f"Correlation agent needs '{k}' from the anomaly agent.")
    started = datetime.now()
    known = {f.name for f in fields(CorrelationConfig)}
    settings = {k: v for k, v in (load_config(state.get("config_path")).get("correlation") or {}).items() if k in known}
    if state.get("splits_path"):                         # rarity from the train period only (no look-ahead)
        settings["baseline_until"] = load_splits(state["splits_path"])["train"][1]
    cfg = CorrelationConfig(**{**settings, **overrides})
    out_dir = Path(state.get("output_dir", "logpulse_out")) / "correlation"
    r = CorrelationAgent(cfg).run(state["anomaly_input_path"], state["windows_parquet_path"], out_dir)
    s = r["correlation_summary"]
    print(f"[correlation] {s['error_lines_in_flagged_windows']:,} error lines -> {s['clues']:,} clues -> "
          f"{s['links']:,} links -> {s['incidents']:,} incidents {s['incidents_by_scope']} ({s['elapsed_seconds']}s)",
          flush=True)
    return {"incidents_path": r["incidents_path"], "incidents": r["incidents"],
            "evidence_graph_path": r["evidence_graph_path"], "incident_lines_path": r["incident_lines_path"],
            "correlation_result": s, "correlation_summary": s,   # same dict; key name used on main
            "trace": [{"node": "correlation", "started": started.isoformat(timespec="seconds"),
                       "seconds": round((datetime.now() - started).total_seconds(), 1), "skipped": False,
                       "summary": f"{s['incidents']} incidents from {s['clues']} clues"}]}


def correlation_node(state: LogPulseState) -> dict[str, Any]:
    return run_correlation(state)
