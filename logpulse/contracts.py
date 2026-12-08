"""
contracts.py - the data contracts every LogPulse agent writes and reads (docs/DAY2_PLAN.md section 3.1).

Parquet files use exactly these column names. Fields typed list[dict] are stored as JSON strings in Parquet
(`*_json` helpers below); plain lists are Parquet list columns.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

Severity = Literal["low", "medium", "high"]
EntityType = Literal["system", "rack", "midplane"]
SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2}


class AnomalyEvent(BaseModel):
    """W1 -> anomaly/anomaly_events.parquet: one anomalous (window, entity)."""
    anomaly_id: str
    window_start: str
    window_end: str
    entity_type: EntityType
    entity_id: str
    rack: str | None
    midplane: str | None
    components: list[str]
    score: float                 # window anomaly_score x the entity's share of the window's errors
    entity_error_z: float        # entity's own trailing robust z (0 for system rows)
    error_share: float           # entity's share of the window's ERROR+ lines
    error_events: int
    classification: Literal["anomaly", "early_warning"]
    severity: Severity
    top_event_ids: list[str]
    evidence_line_ids: list[int]
    split: str


class Incident(BaseModel):
    """W2 -> correlation/incidents.parquet."""
    incident_id: str
    start_ts: str
    end_ts: str
    entity_type: EntityType
    entity_id: str
    racks: list[str]
    midplanes: list[str]
    components: list[str]
    anomaly_ids: list[str]
    peak_severity: Severity
    peak_score: float
    n_anomalies: int
    n_lines: int                 # WARNING+ lines of the incident's location inside [start_ts, end_ts]
    title: str
    title_by: Literal["llm", "template"]
    topology_path: list[str]
    top_templates: list[dict]    # [{event_id, template, count}]
    depends_on: list[dict]       # [{from, to, source: "declared", in_incident}]
    root_cause: list[dict]       # [{entity, type, score, earliness, severity, out_degree, pagerank, why}]
    n_edges: int
    storm_id: str | None = None
    absent_fields_note: str
    split: str


class TimelineEvent(BaseModel):
    """W2 -> correlation/incident_timelines.parquet."""
    incident_id: str
    ts: str
    event_id: str
    template: str
    level: str
    component: str
    count: int
    first_line_id: int


class TraceStep(BaseModel):
    """Appended to state['trace'] by every node."""
    node: str
    started: str
    seconds: float
    skipped: bool = False
    summary: str = ""
