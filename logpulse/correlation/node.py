"""node.py - wraps the CorrelationAgent as a LogPulse pipeline node."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from logpulse.correlation.correlation_agent import CorrelationAgent, CorrelationConfig
from logpulse.state import LogPulseState


def run_correlation(state: LogPulseState, config: CorrelationConfig | None = None) -> dict[str, Any]:
    logs = state.get("anomaly_input_path")
    windows = state.get("windows_parquet_path")
    if not logs or not windows:
        raise KeyError("Correlation agent needs 'anomaly_input_path' and 'windows_parquet_path' "
                       "from the anomaly agent.")
    out_dir = Path(state.get("output_dir", "logpulse_out")) / "correlation"
    print("[correlation] linking clues into incidents", flush=True)
    result = CorrelationAgent(config).run(logs, windows, out_dir)
    s = result["correlation_summary"]
    print(f"[correlation] {s['clues']:,} clues, {s['links']:,} links -> {s['incidents']:,} incidents "
          f"({s['elapsed_seconds']:.1f}s)", flush=True)
    return result


def correlation_node(state: LogPulseState) -> dict[str, Any]:
    """LangGraph-compatible node."""
    return run_correlation(state)
