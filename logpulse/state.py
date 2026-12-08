"""
state.py - the shared state every LogPulse agent reads from and writes to.

Each agent is a function `node(state) -> dict` that returns ONLY the keys it changes,
so it works both in a plain Python loop and as a LangGraph node.

    Parser       -> parsed_path, templates_path, drain_state_path, parse_summary, parse_warnings
    Anomaly + W1 -> anomaly_input_path, windows_parquet_path, anomaly_summary_path, anomalies, anomaly_result,
                    splits_path, onsets_path, template_flags_path, entity_windows_path, anomaly_events_path,
                    n_anomaly_events, foundation_summary
    Correlation  -> incidents_path, incidents, evidence_graph_path, incident_lines_path, correlation_result
    Prediction   -> risk_forecast_path, prediction_metrics_path, system_risk_path, system_risk, risk_forecast,
                    prediction_result
    every node   -> trace (appended)
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class LogPulseState(TypedDict, total=False):
    # ---- inputs ----
    log_path: str                 # raw BGL log to analyse
    output_dir: str               # where agents write their files
    parser_mode: str              # "auto" | "train" | "infer"
    drain_state_path: str         # Drain3 templates (written in train, read in infer)
    window_size: str              # anomaly window, e.g. "5m"
    config_path: str              # config/logpulse.yaml (default if absent)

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

    # ---- W1 foundation ----
    splits_path: str              # splits.json (train / val / test / holdout)
    onsets_path: str              # onsets.parquet (LABELS: targets and evaluation only)
    template_flags_path: str      # template_flags.parquet (proxy keyword flags)
    entity_windows_path: str      # per-rack and per-midplane window metrics
    anomaly_events_path: str      # anomalous (window, entity) rows
    n_anomaly_events: int
    foundation_summary: dict[str, Any]

    # ---- W2 correlation (teammate's agent: logpulse/correlation) ----
    incidents_path: str                  # correlation/incidents.json (all incidents, by start time)
    incidents: list[dict[str, Any]]      # top 50 incidents by peak anomaly score
    evidence_graph_path: str             # correlation/evidence_graph.json (clues and links)
    incident_lines_path: str             # correlation/incident_lines.parquet (line_id -> incident_id)
    correlation_result: dict[str, Any]   # correlation_summary.json
    correlation_summary: dict[str, Any]  # same as correlation_result (name used on main)

    # ---- W3 prediction ----
    risk_forecast_path: str              # prediction/risk_forecast.json (one rating per incident)
    prediction_metrics_path: str         # prediction/prediction_metrics.json (tuning, tiers, evaluation)
    system_risk_path: str                # prediction/system_risk.json (hourly Elevated / Guarded / Normal gauge)
    system_risk: dict[str, Any]          # latest level + its evaluation
    risk_forecast: list[dict[str, Any]]  # top 50 High-risk incidents
    prediction_result: dict[str, Any]    # chosen model, tiers, test/holdout metrics

    # ---- every node ----
    trace: Annotated[list[dict[str, Any]], operator.add]
