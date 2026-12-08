"""Data contracts for the anomaly agent."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AnomalyRequest(BaseModel):
    """Configuration for an AnomalyAgent run."""

    parsed_parquet_path: str
    output_dir: str = "artifacts/anomalies"
    window_size: str = "5m"
    rolling_windows: int = 24
    anomaly_z_threshold: float = 4.0
    warning_z_threshold: float = 2.5
    min_error_events: int = 3
    top_k_evidence: int = 25
    # Global baseline statistics (median, MAD, template rarity) use only windows before this time
    # (the end of the train split), so scoring never looks at the future. None = all windows (old behaviour).
    baseline_until: str | None = None


class AnomalyEvidence(BaseModel):
    """Concrete log evidence explaining why a window was flagged."""

    window_start: str
    window_end: str
    classification: str
    anomaly_score: float
    total_events: int
    error_events: int
    fatal_events: int
    error_rate: float
    error_z: float = 0.0
    rate_z: float = 0.0
    rarity_z: float = 0.0
    volume_z: float = 0.0
    ground_truth_alerts: int = 0
    unique_services: int = 1
    top_services: list[str] = Field(default_factory=list)
    top_racks: list[str] = Field(default_factory=list)
    top_event_ids: list[str] = Field(default_factory=list)
    top_templates: list[str] = Field(default_factory=list)
    sample_logs: list[dict[str, Any]] = Field(default_factory=list)


class EarlyWarningSignal(BaseModel):
    """Early-warning precursor window paired with any subsequent escalation."""

    warning_window_start: str
    warning_window_end: str
    anomaly_score: float
    rate_z: float = 0.0
    rarity_z: float = 0.0
    error_events: int = 0
    warning_events: int = 0
    top_services: list[str] = Field(default_factory=list)
    top_templates: list[str] = Field(default_factory=list)
    sample_logs: list[dict[str, Any]] = Field(default_factory=list)
    precedes_anomaly: bool = False
    lead_time_minutes: int | None = None
    escalated_window_start: str | None = None
    escalated_score: float | None = None
    escalated_sample_logs: list[dict[str, Any]] = Field(default_factory=list)


class RareCriticalPattern(BaseModel):
    """Rare critical template (<=5 dataset occurrences at ERROR+) with concrete evidence."""

    event_id: str
    template: str
    service: str
    level: str
    occurrences: int
    sample_logs: list[dict[str, Any]] = Field(default_factory=list)


class AnomalyWindow(BaseModel):
    """Time-window metrics and anomaly classification."""

    window_start: str
    window_end: str
    total_events: int
    error_events: int
    fatal_events: int
    warning_events: int
    error_rate: float
    unique_services: int
    unique_resources: int
    unique_templates: int
    rarity_critical_score: float
    error_z: float
    rate_z: float
    rarity_z: float
    volume_z: float
    anomaly_score: float
    classification: str  # normal | benign_volume_spike | early_warning | anomaly
    ground_truth_alerts: int = 0


class AnomalyResult(BaseModel):
    """Structured output returned by AnomalyAgent to Correlation & Prediction agents."""

    parsed_parquet_path: str
    window_size: str
    windows_parquet_path: str
    anomalies_json_path: str
    summary_path: str
    total_windows: int
    anomaly_windows: int
    early_warning_windows: int
    benign_volume_spikes: int
    baseline_median_events_per_window: float
    baseline_median_error_rate: float
    elapsed_seconds: float
    validation_metrics: dict[str, Any] = Field(default_factory=dict)
    top_anomalies: list[AnomalyEvidence] = Field(default_factory=list)
    precursor_windows_count: int = 0
    early_warning_signals: list[EarlyWarningSignal] = Field(default_factory=list)
    multi_service_patterns: list[AnomalyEvidence] = Field(default_factory=list)
    rare_critical_patterns: list[RareCriticalPattern] = Field(default_factory=list)
    benign_spike_examples: list[AnomalyEvidence] = Field(default_factory=list)


