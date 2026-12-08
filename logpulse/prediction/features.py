"""
features.py - turn the correlation agent's incidents into one feature row per incident.

Inputs from the correlation agent: incidents.json (one record per incident) and incident_lines.parquet
(line_id -> incident_id for every ERROR+ line in the incident). Incidents can overlap in time (different places),
so per-incident numbers come from the incident's OWN lines, not from everything logged in that period.

Two feature sets:

    EARLY  what is known 5 minutes after the incident's first error: its own lines in [start, start + 5 min),
           the anomaly agent's scores for the window it started in, and history before it. Used by the model.
    FULL   the correlation agent's whole-incident numbers (known only after it ends). Reference only.

Labels (`is_alert`) only build `labelled_alerts` / `first_window_alerts` (target and evaluation), never features.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import polars as pl

from logpulse.anomaly.foundation import holdout_expr, split_expr

LABEL_COLS = {"labelled_alerts", "first_window_alerts", "ground_truth_alerts", "is_alert", "label", "severe"}

EARLY_FEATURES = [
    # the incident's own ERROR+ lines in its first 5 minutes
    "e_lines", "e_fatal", "e_racks", "e_midplanes", "e_nodes", "e_components", "e_templates", "e_clue_places",
    # the anomaly agent's scores for the 5-minute window the incident started in (train-only baselines)
    "w_score", "w_is_anomaly", "w_error_rate", "w_error_z", "w_rate_z", "w_rarity_z", "w_volume_z",
    # history before the incident
    "h_incidents_24h", "h_minutes_since_prev",
]
# Proxy-metric lines (W1 template flags, any level) on the incident's first-5-minute midplanes. They NAME the risk
# pattern; they are not model inputs (adding them did not improve cross-validated average precision).
PROXY_COLUMNS = ["p_corrected", "p_timeout_retry", "p_restart"]
FULL_FEATURES = ["f_windows", "f_clues", "f_peak", "f_error_lines", "f_fatal", "f_duration", "f_is_anomaly",
                 "f_racks", "f_midplanes", "f_nodes", "f_components", "f_confidence", "f_scope"]

LABELS = {
    "e_lines": "ERROR+ lines in the first 5 min", "e_fatal": "FATAL lines in the first 5 min",
    "e_racks": "racks with errors in the first 5 min", "e_midplanes": "midplanes with errors in the first 5 min",
    "e_nodes": "nodes with errors in the first 5 min", "e_components": "components with errors in the first 5 min",
    "e_templates": "distinct error message types in the first 5 min",
    "e_clue_places": "error locations (midplanes or system services) in the first 5 min",
    "w_score": "anomaly score of the starting window", "w_is_anomaly": "starting window classed as anomaly",
    "w_error_rate": "share of ERROR+ lines in the starting window", "w_error_z": "error spike vs normal",
    "w_rate_z": "error-rate spike vs normal", "w_rarity_z": "rare message types vs normal", "w_volume_z": "log volume vs normal",
    "h_incidents_24h": "incidents in the previous 24 h", "h_minutes_since_prev": "minutes since the previous incident started",
    "p_corrected": "corrected memory/cache errors in the first 5 min (resource-pressure proxy)",
    "p_timeout_retry": "timeout / retry lines in the first 5 min (latency proxy)",
    "p_restart": "restart / reboot lines in the first 5 min",
    "f_windows": "flagged windows in the incident", "f_clues": "clues in the incident", "f_peak": "peak anomaly score",
    "f_error_lines": "ERROR+ lines in the incident", "f_fatal": "FATAL lines in the incident",
    "f_duration": "incident duration (min)", "f_is_anomaly": "incident has anomaly windows", "f_racks": "racks affected",
    "f_midplanes": "midplanes affected", "f_nodes": "nodes affected", "f_components": "components affected",
    "f_confidence": "root-cause confidence", "f_scope": "scope (node .. system-wide)",
}
_CONF = {"high": 2, "medium": 1, "low": 0}
_SCOPE = {"node": 0, "midplane": 1, "system_service": 1, "rack": 2, "multi_rack": 3, "system_wide": 4}


def load_incidents(path: str | Path) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def incident_table(incidents: list[dict[str, Any]]) -> pl.DataFrame:
    """Ids, times and FULL features from incidents.json."""
    rows = [{
        "incident_id": i["incident_id"], "start": i["start_time"], "end": i["end_time"],
        "f_windows": i["flagged_windows"], "f_clues": i["clues"], "f_peak": float(i["peak_anomaly_score"]),
        "f_error_lines": i["error_lines"], "f_fatal": i["fatal_events"], "f_duration": float(i["duration_minutes"]),
        "f_is_anomaly": int(i["kind"] == "anomaly"), "f_racks": len(i["racks"]), "f_midplanes": i["midplanes_count"],
        "f_nodes": i["nodes_count"], "f_components": len(i["services"]),
        "f_confidence": _CONF.get(i["root_cause"]["confidence"], 0), "f_scope": _SCOPE.get(i["scope"], 0),
    } for i in incidents]
    schema = {"incident_id": pl.String, "start": pl.String, "end": pl.String, **{c: pl.Float64 for c in FULL_FEATURES}}
    df = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)
    return df.with_columns(pl.col("start").str.to_datetime(time_unit="us"),
                           pl.col("end").str.to_datetime(time_unit="us")).sort("start", "incident_id")


def incident_lines(incident_lines_path: str | Path, parsed_path: str | Path) -> pl.DataFrame:
    """Every ERROR+ line of every incident, with the columns features (and evaluation) need."""
    return (pl.scan_parquet(incident_lines_path)
              .join(pl.scan_parquet(parsed_path).select("line_id", pl.col("timestamp").cast(pl.Datetime("us")), "rack",
                                                        "resource", "service", "event_id", "severity_rank", "is_alert"),
                    on="line_id", how="inner")
              .with_columns(pl.col("resource").str.extract(r"^(R\d+-M\d+)", 1).alias("midplane"))
              .collect())


def early_features(inc: pl.DataFrame, lines: pl.DataFrame, windows_path: str | Path, parsed_path: str | Path,
                   window_minutes: int = 5, flags_path: str | Path | None = None) -> pl.DataFrame:
    """EARLY features + the two label columns (labelled_alerts, first_window_alerts; evaluation only)."""
    win = timedelta(minutes=window_minutes)
    g = lines.join(inc.select("incident_id", "start"), on="incident_id")
    first = g.filter(pl.col("timestamp") < pl.col("start") + win)
    out = inc.select("incident_id", "start").join(
        first.group_by("incident_id").agg(
            pl.len().alias("e_lines"), (pl.col("severity_rank") >= 60).sum().alias("e_fatal"),
            pl.col("rack").drop_nulls().n_unique().alias("e_racks"),
            pl.col("midplane").drop_nulls().n_unique().alias("e_midplanes"),
            pl.col("resource").drop_nulls().n_unique().alias("e_nodes"),
            pl.col("service").drop_nulls().n_unique().alias("e_components"),
            pl.col("event_id").drop_nulls().n_unique().alias("e_templates"),
            pl.col("midplane").fill_null(pl.col("service")).n_unique().alias("e_clue_places"),
            pl.col("is_alert").sum().alias("first_window_alerts")),
        on="incident_id", how="left")
    out = out.join(g.group_by("incident_id").agg(pl.col("is_alert").sum().alias("labelled_alerts")), on="incident_id", how="left")

    w = (pl.read_parquet(windows_path)
           .select(pl.col("window_start").cast(pl.Datetime("us")).alias("window"),
                   pl.col("anomaly_score").alias("w_score"),
                   (pl.col("classification") == "anomaly").cast(pl.Float64).alias("w_is_anomaly"),
                   pl.col("error_rate").alias("w_error_rate"), pl.col("error_z").alias("w_error_z"),
                   pl.col("rate_z").alias("w_rate_z"), pl.col("rarity_z").alias("w_rarity_z"),
                   pl.col("volume_z").alias("w_volume_z")))
    out = (out.with_columns(pl.col("start").dt.truncate(f"{window_minutes}m").alias("window"))
              .join(w, on="window", how="left").drop("window"))

    # proxy metrics: flagged lines (any level) on the incident's first-5-minute midplanes, in [start, start + 5 min)
    if flags_path and Path(flags_path).exists():
        flags = pl.read_parquet(flags_path).select("event_id", "is_corrected", "is_timeout_retry", "is_restart")
        flagged = (pl.scan_parquet(parsed_path).filter(pl.col("timestamp").is_not_null())
                     .select(pl.col("timestamp").cast(pl.Datetime("us")), "event_id",
                             pl.col("resource").str.extract(r"^(R\d+-M\d+)", 1).alias("midplane"))
                     .join(flags.lazy(), on="event_id", how="inner")
                     .filter((pl.col("is_corrected") | pl.col("is_timeout_retry") | pl.col("is_restart"))
                             & pl.col("midplane").is_not_null())
                     .sort("timestamp").collect())
        places = first.select("incident_id", "start", "midplane").drop_nulls().unique().sort("start")
        prox = (flagged.join_asof(places, left_on="timestamp", right_on="start", by="midplane", strategy="backward",
                                  check_sortedness=False)   # both sides are sorted by time
                       .filter(pl.col("incident_id").is_not_null() & (pl.col("timestamp") < pl.col("start") + win))
                       .group_by("incident_id")
                       .agg(pl.col("is_corrected").sum().alias("p_corrected"),
                            pl.col("is_timeout_retry").sum().alias("p_timeout_retry"),
                            pl.col("is_restart").sum().alias("p_restart")))
        out = out.join(prox, on="incident_id", how="left")
    else:
        out = out.with_columns(pl.lit(0.0).alias(c) for c in PROXY_COLUMNS)

    # history: incidents that STARTED before this one (their start is known; their size may not be yet)
    starts = inc.sort("start")["start"].to_list()
    ids = inc.sort("start")["incident_id"].to_list()
    counts, since, lo = [], [], 0
    for k, s in enumerate(starts):
        while starts[lo] < s - timedelta(hours=24):
            lo += 1
        counts.append(k - lo)
        since.append(float(min((s - starts[k - 1]).total_seconds() / 60, 7 * 24 * 60)) if k else 7 * 24 * 60.0)
    out = out.join(pl.DataFrame({"incident_id": ids, "h_incidents_24h": counts, "h_minutes_since_prev": since}),
                   on="incident_id", how="left")
    cols = EARLY_FEATURES + PROXY_COLUMNS + ["labelled_alerts", "first_window_alerts"]
    return out.select("incident_id", *[pl.col(c).cast(pl.Float64).fill_null(0.0) for c in cols])


def build_table(incidents: list[dict[str, Any]], windows_path: str | Path, parsed_path: str | Path,
                incident_lines_path: str | Path, splits: dict[str, Any], window_minutes: int = 5,
                flags_path: str | Path | None = None) -> pl.DataFrame:
    """One row per incident: ids, split, EARLY + FULL features, label columns (target and evaluation only)."""
    inc = incident_table(incidents)
    if inc.height == 0:
        return inc
    lines = incident_lines(incident_lines_path, parsed_path)
    early = early_features(inc, lines, windows_path, parsed_path, window_minutes, flags_path)
    return (inc.join(early, on="incident_id", how="left")
               .with_columns(split_expr("start", splits).alias("split"), holdout_expr("start", splits).alias("is_holdout"))
               .sort("start", "incident_id"))
