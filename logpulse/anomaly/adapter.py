"""
adapter.py - convert the parser's bgl_structured.parquet into the anomaly agent's input schema.

Vectorised (polars) conversion. Converts the full 4.7M-line BGL parquet in seconds instead of minutes.

Mapping (parser column -> anomaly column):
    line_num -> line_id         timestamp -> timestamp        unix_ts -> epoch
    node -> resource ("UNKNOWN" for NULL/-/UNKNOWN_LOCATION)    rack -> rack
    type -> subsystem           component -> service          level -> level + severity_rank
    ground_truth_label -> label is_anomaly -> is_alert (evaluation only, never a detection input)
    event_id, event_template    extracted_params (JSON) -> parameters    raw_message -> message
    is_malformed -> parse_ok (negated)
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

SEVERITY_RANK = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "SEVERE": 50, "FATAL": 60,
                 "FAILURE": 70, "UNKNOWN": 0}
LEVEL_ALIASES = {"TRACE": "DEBUG", "NOTICE": "INFO", "WARN": "WARNING", "ERR": "ERROR",
                 "CRIT": "FATAL", "CRITICAL": "FATAL", "EMERG": "FAILURE", "PANIC": "FAILURE"}

ANOMALY_INPUT_SCHEMA = pa.schema([
    ("line_id", pa.int64()),
    ("timestamp", pa.timestamp("us")),
    ("epoch", pa.float64()),
    ("resource", pa.string()),
    ("rack", pa.string()),
    ("subsystem", pa.string()),
    ("service", pa.string()),
    ("level", pa.string()),
    ("severity_rank", pa.int16()),
    ("label", pa.string()),
    ("is_alert", pa.bool_()),
    ("event_id", pa.string()),
    ("event_template", pa.string()),
    ("parameters", pa.list_(pa.string())),
    ("message", pa.string()),
    ("parse_ok", pa.bool_()),
])


def _text(col: str, default: str) -> pl.Expr:
    """String column, stripped, with nulls/empties replaced by a default."""
    c = pl.col(col).cast(pl.String).str.strip_chars()
    return pl.when(c.is_null() | (c == "")).then(pl.lit(default)).otherwise(c)


def to_anomaly_input(parsed_path: str | Path, out_path: str | Path) -> Path:
    """Write the anomaly agent's parsed_logs.parquet from the parser's bgl_structured.parquet."""
    parsed_path, out_path = Path(parsed_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lf = pl.scan_parquet(parsed_path)

    level_upper = pl.col("level").cast(pl.String).str.strip_chars().str.to_uppercase()
    level = (level_upper.replace(LEVEL_ALIASES))
    level = pl.when(level.is_in(list(SEVERITY_RANK))).then(level).otherwise(pl.lit("UNKNOWN"))
    label = _text("ground_truth_label", "-")
    node = _text("node", "UNKNOWN")
    rack = pl.col("rack").cast(pl.String).str.strip_chars()

    df = lf.select(
        pl.col("line_num").cast(pl.Int64).alias("line_id"),
        pl.col("timestamp").cast(pl.Datetime("us")).alias("timestamp"),
        pl.col("unix_ts").cast(pl.Float64).alias("epoch"),
        pl.when(node.is_in(["NULL", "-", "UNKNOWN_LOCATION"])).then(pl.lit("UNKNOWN")).otherwise(node)
          .alias("resource"),
        pl.when(rack.is_null() | rack.is_in(["", "NULL"])).then(None).otherwise(rack).alias("rack"),
        _text("type", "UNKNOWN").alias("subsystem"),
        _text("component", "UNKNOWN").alias("service"),
        level.alias("level"),
        level.replace_strict(SEVERITY_RANK, default=0).cast(pl.Int16).alias("severity_rank"),
        label.alias("label"),
        (pl.col("is_anomaly").fill_null(False) | (label != "-")).alias("is_alert"),
        _text("event_id", "E0000").alias("event_id"),
        pl.col("event_template").cast(pl.String).str.strip_chars().fill_null("").alias("event_template"),
        pl.col("extracted_params").cast(pl.String).str.json_decode(pl.List(pl.String))
          .fill_null(pl.lit([], dtype=pl.List(pl.String))).alias("parameters"),
        pl.col("raw_message").cast(pl.String).str.strip_chars().fill_null("").alias("message"),
        (~pl.col("is_malformed").fill_null(False)).alias("parse_ok"),
    ).collect()

    pq.write_table(df.to_arrow().cast(ANOMALY_INPUT_SCHEMA), out_path, compression="snappy")
    return out_path
