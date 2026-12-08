"""
node.py - wraps the AnomalyAgent as a LogPulse pipeline node.

Reads `parsed_path` (the parser's bgl_structured.parquet), converts it with the vectorised adapter,
runs the AnomalyAgent and writes its results back into the shared state.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from logpulse.anomaly.adapter import to_anomaly_input
from logpulse.anomaly.anomaly_agent import AnomalyAgent
from logpulse.anomaly.schemas import AnomalyRequest
from logpulse.state import LogPulseState


def run_anomaly(state: LogPulseState, **request_overrides: Any) -> dict[str, Any]:
    parsed = state.get("parsed_path")
    if not parsed:
        raise KeyError("Anomaly agent needs 'parsed_path' from the parser agent.")
    out_dir = Path(state.get("output_dir", "logpulse_out")) / "anomaly"

    print("[anomaly] converting parser output", flush=True)
    input_path = to_anomaly_input(parsed, out_dir / "parsed_logs.parquet")

    print("[anomaly] scoring windows", flush=True)
    request = AnomalyRequest(parsed_parquet_path=str(input_path), output_dir=str(out_dir),
                             window_size=state.get("window_size", "5m"), **request_overrides)
    result = AnomalyAgent().run(request)

    anomalies = json.loads(Path(result.anomalies_json_path).read_text(encoding="utf-8"))
    summary = result.model_dump(exclude={"top_anomalies", "multi_service_patterns", "benign_spike_examples"})
    print(f"[anomaly] {result.total_windows:,} windows: {result.anomaly_windows:,} anomaly, "
          f"{result.early_warning_windows:,} early_warning, {result.benign_volume_spikes:,} benign spikes "
          f"({result.elapsed_seconds:.1f}s)", flush=True)
    return {
        "anomaly_input_path": str(input_path),
        "windows_parquet_path": result.windows_parquet_path,
        "anomaly_summary_path": result.summary_path,
        "anomalies": anomalies,
        "anomaly_result": summary,
    }


def anomaly_node(state: LogPulseState) -> dict[str, Any]:
    """LangGraph-compatible node."""
    return run_anomaly(state)
