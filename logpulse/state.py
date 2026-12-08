"""
state.py - the shared state every LogPulse agent reads from and writes to.

Each agent is a function `node(state) -> dict` that returns ONLY the keys it changes,
so it works both in a plain Python loop and as a LangGraph node.

    Parser   -> parsed_path, templates_path, drain_state_path, parse_summary, parse_warnings
    Anomaly  -> anomaly_input_path, windows_parquet_path, anomaly_summary_path, anomalies, anomaly_result
    Correlation -> incidents, incidents_path, evidence_graph_path, correlation_summary
"""

from __future__ import annotations

from typing import Any, TypedDict


class LogPulseState(TypedDict, total=False):
    # ---- inputs ----
    log_path: str                 # raw BGL log to analyse
    output_dir: str               # where agents write their files
    parser_mode: str              # "auto" | "train" | "infer"
    drain_state_path: str         # Drain3 templates (written in train, read in infer)
    window_size: str              # anomaly window, e.g. "5m"

    # ---- parser agent ----
    parsed_path: str              # bgl_structured.parquet
    templates_path: str           # bgl_templates.csv
    parse_summary: dict[str, Any] # compact facts (counts, findings) for downstream agents
    parse_warnings: list[str]     # data-quality issues the parser noticed

    # ---- anomaly agent ----
    anomaly_input_path: str       # parsed_logs.parquet in the anomaly agent's schema
    windows_parquet_path: str     # every window with scores + classification
    anomaly_summary_path: str     # full AnomalyResult as JSON
    anomalies: list[dict[str, Any]]      # top flagged windows with evidence
    anomaly_result: dict[str, Any]       # counts, validation metrics, early-warning signals

    # ---- correlation agent ----
    incidents: list[dict[str, Any]]      # top incidents (by peak anomaly score) with root cause + timeline
    incidents_path: str                  # all incidents (incidents.json)
    evidence_graph_path: str             # clues and the links between them
    correlation_summary: dict[str, Any]  # counts, scopes, top root causes
