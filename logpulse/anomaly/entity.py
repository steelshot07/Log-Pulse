"""
entity.py - W1 part 2: per-rack / per-midplane window metrics and anomalies that say WHERE, not only WHEN.

    entity_windows.parquet  window metrics per (window_start, rack) and (window_start, midplane),
                            incl. proxy counts and a trailing robust z of the entity's error count
    anomaly_events.parquet  one row per anomalous (window, entity), with components, top templates and
                            evidence line ids. Every flagged system window gets at least one row.

No label column is read here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from logpulse.anomaly.foundation import holdout_expr, split_expr

FLAG_COLS = ["is_corrected", "is_timeout_retry", "is_restart"]


def line_table(parsed_logs: str | Path, structured: str | Path, flags: pl.DataFrame, window: str) -> pl.LazyFrame:
    """Every parsed line with location, flags and its window (lazy)."""
    return (pl.scan_parquet(parsed_logs)
              .filter(pl.col("timestamp").is_not_null())
              .select("line_id", "timestamp", "resource", "rack", "service", "level", "severity_rank", "event_id")
              .join(pl.scan_parquet(structured).select(pl.col("line_num").cast(pl.Int64).alias("line_id"),
                                                       pl.col("midplane").cast(pl.String),
                                                       pl.col("nodecard").cast(pl.String)),
                    on="line_id", how="left")
              .join(flags.lazy().select("event_id", *FLAG_COLS), on="event_id", how="left")
              .with_columns([pl.col(c).fill_null(False) for c in FLAG_COLS])
              .with_columns(pl.col("timestamp").dt.truncate(window).alias("window_start")))


def _robust_trailing_z(x: pl.Expr, over: str, n: int, floor: float) -> pl.Expr:
    med = x.shift(1).rolling_median(window_size=n, min_samples=1).over(over).fill_null(0.0)
    dev = (x - med).abs()
    mad = dev.shift(1).rolling_median(window_size=n, min_samples=1).over(over).fill_null(0.0)
    scale = pl.max_horizontal(1.4826 * mad, pl.lit(floor))
    return (x - med) / scale


def entity_windows(lines: pl.LazyFrame, splits: dict[str, Any], cfg: dict[str, Any]) -> pl.DataFrame:
    n = cfg["entity"]["baseline_windows"]
    parts = []
    for etype, col in (("rack", "rack"), ("midplane", "midplane")):
        g = (lines.filter(pl.col(col).is_not_null())
                  .group_by("window_start", pl.col(col).alias("entity_id"))
                  .agg(pl.len().cast(pl.Int64).alias("total_events"),
                       (pl.col("severity_rank") >= 40).sum().cast(pl.Int64).alias("error_events"),
                       (pl.col("severity_rank") >= 60).sum().cast(pl.Int64).alias("fatal_events"),
                       (pl.col("severity_rank") == 30).sum().cast(pl.Int64).alias("warning_events"),
                       pl.col("is_corrected").sum().cast(pl.Int64).alias("n_corrected"),
                       pl.col("is_timeout_retry").sum().cast(pl.Int64).alias("n_timeout_retry"),
                       pl.col("is_restart").sum().cast(pl.Int64).alias("n_restart"),
                       pl.col("event_id").n_unique().cast(pl.Int64).alias("unique_templates"),
                       pl.col("resource").n_unique().cast(pl.Int64).alias("n_distinct_nodes"),
                       pl.col("rack").first().alias("rack"))
                  .with_columns(pl.lit(etype).alias("entity_type"))
                  .collect())
        parts.append(g)
    ew = (pl.concat(parts, how="vertical_relaxed")
            .sort(["entity_type", "entity_id", "window_start"])
            .with_columns((pl.col("error_events") / pl.col("total_events")).alias("error_rate")))
    key =(pl.col("entity_type") + ":" + pl.col("entity_id")).alias("_key")
    ew = ew.with_columns(key).with_columns(
        _robust_trailing_z(pl.col("error_events").cast(pl.Float64), "_key", n, 2.0).round(3).alias("error_z"),
        split_expr("window_start", splits).alias("split"),
        holdout_expr("window_start", splits).alias("is_holdout"),
    )
    return ew.select("window_start", "entity_type", "entity_id", "rack", "total_events", "error_events", "fatal_events",
                     "warning_events", "n_corrected", "n_timeout_retry", "n_restart", "unique_templates",
                     "n_distinct_nodes", "error_rate", "error_z", "split", "is_holdout")


def anomaly_events(lines: pl.LazyFrame, windows: pl.DataFrame, ew: pl.DataFrame,
                   splits: dict[str, Any], cfg: dict[str, Any]) -> pl.DataFrame:
    e = cfg["entity"]
    flagged = (windows.filter(pl.col("classification").is_in(["anomaly", "early_warning"]))
                      .select("window_start", "window_end", "classification", "anomaly_score",
                              pl.col("error_events").alias("window_errors")))
    if flagged.height == 0:
        return _empty_events()

    mid = (ew.filter(pl.col("entity_type") == "midplane")
             .join(flagged, on="window_start", how="inner")
             .with_columns((pl.col("error_events") / pl.max_horizontal(pl.col("window_errors"), pl.lit(1))).alias("error_share")))
    qualifies = (pl.col("error_events") >= e["min_errors"]) & (
        (pl.col("error_share") >= e["share_of_window"]) | (pl.col("error_z") >= e["z_threshold"]))
    picked = mid.filter(qualifies)
    # windows with no qualifying midplane: use the top midplane if it holds at least half the errors
    rest = flagged.join(picked.select("window_start").unique(), on="window_start", how="anti")
    top = (mid.join(rest.select("window_start"), on="window_start", how="semi")
              .filter(pl.col("error_events") > 0)
              .sort("error_share", descending=True).group_by("window_start").head(1)
              .filter(pl.col("error_share") >= 0.5))
    picked = pl.concat([picked, top], how="vertical_relaxed")
    system = flagged.join(picked.select("window_start").unique(), on="window_start", how="anti")

    # evidence from ERROR+ lines of the flagged windows (WARNING+ when a window has no ERROR+ line)
    ev = (lines.join(flagged.lazy().select("window_start"), on="window_start", how="semi")
               .filter(pl.col("severity_rank") >= 30)
               .select("window_start", "midplane", "line_id", "timestamp", "service", "severity_rank", "event_id")
               .collect())
    keep = e["evidence_lines"]

    def summarise(df: pl.DataFrame, by: list[str]) -> pl.DataFrame:
        err = df.filter(pl.col("severity_rank") >= 40)
        src = pl.concat([err, df.join(err.select(by).unique(), on=by, how="anti")])
        comps = src.group_by(by).agg(pl.col("service").unique().sort().alias("components"))
        tops = (src.group_by(*by, "event_id").len().sort("len", descending=True)
                   .group_by(by, maintain_order=True).agg(pl.col("event_id").head(5).alias("top_event_ids")))
        evid = (src.sort(["severity_rank", "timestamp"], descending=[True, False])
                   .group_by(by, maintain_order=True).agg(pl.col("line_id").head(keep).alias("evidence_line_ids")))
        return comps.join(tops, on=by).join(evid, on=by)

    mid_sum = summarise(ev.filter(pl.col("midplane").is_not_null()), ["window_start", "midplane"])
    sys_sum = summarise(ev, ["window_start"])

    sev_mid = (pl.when((pl.col("classification") == "anomaly") & (pl.col("error_share") >= 0.5)).then(pl.lit("high"))
                 .when(pl.col("classification") == "anomaly").then(pl.lit("medium")).otherwise(pl.lit("low")))
    a = (picked.join(mid_sum, left_on=["window_start", "entity_id"], right_on=["window_start", "midplane"], how="left")
               .with_columns(pl.lit("midplane").alias("entity_type"), pl.col("entity_id").alias("midplane"),
                             (pl.col("anomaly_score") * pl.col("error_share")).alias("score"),
                             pl.col("error_z").alias("entity_error_z"), sev_mid.alias("severity")))
    sev_sys = pl.when(pl.col("classification") == "anomaly").then(pl.lit("high")).otherwise(pl.lit("low"))
    b = (system.join(sys_sum, on="window_start", how="left")
               .with_columns(pl.lit("system").alias("entity_type"), pl.lit("SYSTEM").alias("entity_id"),
                             pl.lit(None, pl.String).alias("rack"), pl.lit(None, pl.String).alias("midplane"),
                             pl.col("anomaly_score").alias("score"), pl.lit(0.0).alias("entity_error_z"),
                             pl.lit(1.0).alias("error_share"), pl.col("window_errors").alias("error_events"),
                             sev_sys.alias("severity")))
    cols = ["window_start", "window_end", "entity_type", "entity_id", "rack", "midplane", "components", "score",
            "entity_error_z", "error_share", "error_events", "classification", "severity", "top_event_ids",
            "evidence_line_ids"]
    out = (pl.concat([a.select(cols), b.select(cols)], how="vertical_relaxed")
             .with_columns(pl.col("components").fill_null(pl.lit([], pl.List(pl.String))),
                           pl.col("top_event_ids").fill_null(pl.lit([], pl.List(pl.String))),
                           pl.col("evidence_line_ids").fill_null(pl.lit([], pl.List(pl.Int64))),
                           pl.col("score").round(3), pl.col("error_share").round(3),
                           pl.col("error_events").cast(pl.Int64),
                           split_expr("window_start", splits).alias("split"),
                           holdout_expr("window_start", splits).alias("is_holdout"))
             .sort(["window_start", "entity_id"]))
    out = out.with_columns(pl.format("AN-{}", (pl.int_range(pl.len()) + 1).cast(pl.String).str.zfill(6)).alias("anomaly_id"))
    return out.select("anomaly_id", *cols, "split", "is_holdout")


def _empty_events() -> pl.DataFrame:
    return pl.DataFrame(schema={
        "anomaly_id": pl.String, "window_start": pl.Datetime("us"), "window_end": pl.Datetime("us"),
        "entity_type": pl.String, "entity_id": pl.String, "rack": pl.String, "midplane": pl.String,
        "components": pl.List(pl.String), "score": pl.Float64, "entity_error_z": pl.Float64, "error_share": pl.Float64,
        "error_events": pl.Int64, "classification": pl.String, "severity": pl.String,
        "top_event_ids": pl.List(pl.String), "evidence_line_ids": pl.List(pl.Int64), "split": pl.String,
        "is_holdout": pl.Boolean})
