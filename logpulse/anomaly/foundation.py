"""
foundation.py - W1 part 1: time splits, template keyword flags (proxy metrics) and failure onsets.

    splits.json             chronological train / val / test (+ holdout = last 20% of test), purge gaps
    template_flags.parquet  is_corrected / is_timeout_retry / is_restart / is_error_kw per template
    onsets.parquet          LABELS. Start and end of every alert burst per system, rack and midplane.
                            Read only to build prediction targets and for evaluation.

Every other module gets the split of a timestamp from `split_expr` / `split_of`; nobody recomputes splits.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

SPLIT_NAMES = ("train", "val", "test")

# Keyword rules for proxy metrics (FR-D1-28/29). Lowercased template text, regex search.
FLAG_RULES = {
    "is_corrected": r"corrected",                                        # memory / cache pressure proxy
    "is_timeout_retry": r"timeout|timed out|time out|retry|retries|retrying",  # latency proxy
    "is_restart": r"restart|reboot|booting|shutdown|shutting down|starting|has been started",   # restart events
    "is_error_kw": r"error|fail|fatal|panic|exception|interrupt|abort|severe",
}


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #

def make_splits(t0: datetime, t1: datetime, cfg: dict[str, Any]) -> dict[str, Any]:
    s = cfg["splits"]
    span = t1 - t0
    purge = timedelta(minutes=s["purge_minutes"])
    train_end = t0 + span * s["train"]
    val_end = t0 + span * (s["train"] + s["val"])
    test_start = val_end + purge
    holdout_start = t1 - (t1 - test_start) * s["holdout_share_of_test"]
    iso = lambda d: d.isoformat()  # noqa: E731
    return {
        "train": [iso(t0), iso(train_end)],
        "val": [iso(train_end + purge), iso(val_end)],
        "test": [iso(test_start), iso(t1)],
        "holdout": [iso(holdout_start), iso(t1)],
        "purge_minutes": s["purge_minutes"],
        "note": "Chronological. Choose everything on val; evaluate test once; holdout (last part of test) is the final honest number.",
    }


def write_splits(parsed_logs: str | Path, out_path: str | Path, cfg: dict[str, Any]) -> dict[str, Any]:
    r = pl.scan_parquet(parsed_logs).select(pl.col("timestamp").min().alias("a"), pl.col("timestamp").max().alias("b")).collect()
    splits = make_splits(r["a"][0], r["b"][0], cfg)
    Path(out_path).write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits


def load_splits(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


def split_expr(col: str | pl.Expr, splits: dict[str, Any]) -> pl.Expr:
    """Polars expression: 'train' | 'val' | 'test' | 'purge' for a datetime column."""
    c = pl.col(col) if isinstance(col, str) else col
    tr, va, te = (splits[k] for k in SPLIT_NAMES)
    return (pl.when(c < _ts(tr[1])).then(pl.lit("train"))
              .when(c < _ts(va[0])).then(pl.lit("purge"))
              .when(c < _ts(va[1])).then(pl.lit("val"))
              .when(c < _ts(te[0])).then(pl.lit("purge"))
              .otherwise(pl.lit("test")))


def holdout_expr(col: str | pl.Expr, splits: dict[str, Any]) -> pl.Expr:
    c = pl.col(col) if isinstance(col, str) else col
    return c >= _ts(splits["holdout"][0])


def split_of(ts: datetime, splits: dict[str, Any]) -> str:
    return pl.select(split_expr(pl.lit(ts), splits)).item()


# --------------------------------------------------------------------------- #
# Template flags
# --------------------------------------------------------------------------- #

def template_flags(parsed_logs: str | Path) -> pl.DataFrame:
    tpl = (pl.scan_parquet(parsed_logs).select("event_id", "event_template")
             .group_by("event_id").agg(pl.col("event_template").first()).collect())
    low = pl.col("event_template").str.to_lowercase()
    out = tpl.with_columns([low.str.contains(rx).alias(name) for name, rx in FLAG_RULES.items()])
    # startup banners mention retry options ("--reconnect...") but are restarts, not timeouts
    out = out.with_columns((pl.col("is_timeout_retry") & ~low.str.contains("has been started")).alias("is_timeout_retry"))
    return out.sort("event_id")


# --------------------------------------------------------------------------- #
# Onsets (LABELS)
# --------------------------------------------------------------------------- #

def onsets(parsed_logs: str | Path, structured: str | Path, splits: dict[str, Any], cfg: dict[str, Any]) -> pl.DataFrame:
    """Alert bursts per entity: a new burst starts after `quiet_minutes` without alerts on that entity."""
    quiet = timedelta(minutes=cfg["onsets"]["quiet_minutes"])
    alerts = (pl.scan_parquet(parsed_logs).filter(pl.col("is_alert"))
                .select("line_id", "timestamp", "rack", "label")
                .join(pl.scan_parquet(structured).select(pl.col("line_num").cast(pl.Int64).alias("line_id"),
                                                         pl.col("midplane").cast(pl.String)),
                      on="line_id", how="left")
                .collect())
    if alerts.height == 0:
        return pl.DataFrame(schema={"onset_id": pl.String, "entity_type": pl.String, "entity_id": pl.String,
                                    "ts": pl.Datetime("us"), "end_ts": pl.Datetime("us"), "category": pl.String,
                                    "n_lines": pl.Int64, "split": pl.String, "is_holdout": pl.Boolean})
    levels = [("system", pl.lit("SYSTEM")), ("rack", pl.col("rack")), ("midplane", pl.col("midplane"))]
    parts = []
    for etype, ent in levels:
        d = (alerts.with_columns(ent.alias("entity_id")).filter(pl.col("entity_id").is_not_null())
                   .sort(["entity_id", "timestamp"]))
        gap = pl.col("timestamp").diff().over("entity_id")
        d = d.with_columns(((gap.is_null()) | (gap > quiet)).cum_sum().over("entity_id").alias("burst"))
        b = (d.group_by(["entity_id", "burst"])
              .agg(pl.col("timestamp").min().alias("ts"), pl.col("timestamp").max().alias("end_ts"),
                   pl.col("label").mode().first().alias("category"), pl.len().cast(pl.Int64).alias("n_lines"))
              .with_columns(pl.lit(etype).alias("entity_type")))
        parts.append(b)
    out = (pl.concat(parts).sort(["entity_type", "ts", "entity_id"])
             .with_columns(split_expr("ts", splits).alias("split"), holdout_expr("ts", splits).alias("is_holdout")))
    prefix = pl.when(pl.col("entity_type") == "system").then(pl.lit("SYS")).otherwise(pl.col("entity_id"))
    out = out.with_columns(
        pl.format("ON-{}-{}", prefix, (pl.int_range(pl.len()).over("entity_type", "entity_id") + 1).cast(pl.String).str.zfill(4))
          .alias("onset_id"))
    return out.select("onset_id", "entity_type", "entity_id", pl.col("ts").cast(pl.Datetime("us")),
                      pl.col("end_ts").cast(pl.Datetime("us")), "category", "n_lines", "split", "is_holdout")
