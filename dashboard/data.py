"""data.py - cached loaders and live evaluations for the LogPulse dashboard (reads pipeline outputs only)."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import streamlit as st
from sklearn.metrics import roc_auc_score

from logpulse.anomaly.foundation import load_splits, split_expr


def has(out: str, rel: str) -> bool:
    return (Path(out) / rel).exists()


@st.cache_data(show_spinner=False)
def jload(out: str, rel: str):
    return json.loads((Path(out) / rel).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def splits(out: str) -> dict:
    return load_splits(Path(out) / "splits.json")


@st.cache_data(show_spinner=False)
def raw_lines(log_file: str, n: int = 8) -> list[str]:
    p = Path(log_file)
    if not p.exists():
        return []
    with p.open(encoding="utf-8", errors="replace") as fh:
        return [next(fh).rstrip("\n") for _ in range(n)]


@st.cache_data(show_spinner=False)
def parsed_sample(out: str, n: int = 200) -> pd.DataFrame:
    cols = ["line_num", "timestamp", "node", "rack", "midplane", "component", "level", "event_id", "event_template",
            "raw_message", "burst_id"]
    return pl.scan_parquet(Path(out) / "bgl_structured.parquet").select(cols).head(n).collect().to_pandas()


@st.cache_data(show_spinner=False)
def templates(out: str) -> pd.DataFrame:
    return pd.read_csv(Path(out) / "bgl_templates.csv")


@st.cache_data(show_spinner=False)
def windows(out: str) -> pd.DataFrame:
    return pl.read_parquet(Path(out) / "anomaly/anomaly_windows.parquet").to_pandas()


@st.cache_data(show_spinner=False)
def windows_daily(out: str) -> pd.DataFrame:
    w = pl.read_parquet(Path(out) / "anomaly/anomaly_windows.parquet").with_columns(pl.col("window_start").dt.date().alias("day"))
    d = w.group_by("day").agg(
        (pl.col("classification") == "anomaly").sum().alias("anomaly windows"),
        (pl.col("classification") == "early_warning").sum().alias("early_warning windows"),
        (pl.col("ground_truth_alerts") > 0).sum().alias("windows with labelled alerts (evaluation only)"),
    ).sort("day")
    return d.to_pandas().melt("day", var_name="series", value_name="windows")


@st.cache_data(show_spinner=False)
def parquet(out: str, rel: str) -> pd.DataFrame:
    return pl.read_parquet(Path(out) / rel).to_pandas()


@st.cache_data(show_spinner=False)
def incidents(out: str) -> tuple[list[dict], pd.DataFrame]:
    inc = jload(out, "correlation/incidents.json")
    df = pd.DataFrame([{
        "incident_id": i["incident_id"], "start": i["start_time"][:19], "end": i["end_time"][:19],
        "minutes": i["duration_minutes"], "scope": i["scope"], "kind": i["kind"], "error_lines": i["error_lines"],
        "fatal": i["fatal_events"], "racks": len(i["racks"]), "midplanes": i["midplanes_count"],
        "root_cause_rack": i["root_cause"]["rack"], "root_cause_event": i["root_cause"]["event_id"],
        "confidence": i["root_cause"]["confidence"], "peak_score": i["peak_anomaly_score"],
        "explanation": i["explanation"]} for i in inc])
    return inc, df


@st.cache_data(show_spinner=False)
def forecast(out: str) -> tuple[list[dict], pd.DataFrame]:
    rf = jload(out, "prediction/risk_forecast.json")
    df = pd.DataFrame([{
        "incident_id": r["incident_id"], "start": str(r["start"])[:19], "split": r["split"],
        "holdout": r["is_holdout"], "tier": r["risk_tier"], "risk_score": r["risk_score"],
        "pattern": r["risk_pattern"], "scope": r.get("scope"), "llm_note": bool(r.get("note") and
                                                                              r["note"].get("source") == "llm")}
        for r in rf])
    return rf, df


@st.cache_data(show_spinner="Scoring incidents against the labelled alerts...")
def incident_truth(out: str) -> pl.DataFrame:
    """Per incident: labelled alert lines in total and in the first 5 minutes (labels: evaluation only)."""
    o = Path(out)
    alerts = (pl.scan_parquet(o / "anomaly/parsed_logs.parquet").filter(pl.col("is_alert"))
              .select("line_id", "timestamp", "rack", "event_id").collect())
    inc, _ = incidents(out)
    meta = (pl.DataFrame({"incident_id": [i["incident_id"] for i in inc], "start": [i["start_time"] for i in inc]})
            .with_columns(pl.col("start").str.to_datetime(time_unit="us")))
    lines = pl.read_parquet(o / "correlation/incident_lines.parquet").join(alerts, on="line_id").join(meta, on="incident_id")
    agg = lines.group_by("incident_id").agg(
        pl.len().alias("alerts"),
        (pl.col("timestamp") < pl.col("start") + timedelta(minutes=5)).sum().alias("alerts_first_5min"))
    return meta.join(agg, on="incident_id", how="left").fill_null(0)


@st.cache_data(show_spinner="Evaluating correlation incidents...")
def correlation_eval(out: str) -> pd.DataFrame:
    o = Path(out)
    sp = splits(out)
    inc, _ = incidents(out)
    meta = (pl.DataFrame({"incident_id": [i["incident_id"] for i in inc], "start": [i["start_time"] for i in inc],
                          "p_rack": [i["root_cause"]["rack"] for i in inc],
                          "p_evt": [i["root_cause"]["event_id"] for i in inc],
                          "n_racks": [len(i["racks"]) for i in inc]})
            .with_columns(pl.col("start").str.to_datetime(time_unit="us"))
            .with_columns(split_expr("start", sp).alias("split")))
    alerts = (pl.scan_parquet(o / "anomaly/parsed_logs.parquet").filter(pl.col("is_alert"))
              .select("line_id", "timestamp", "rack", "event_id").collect()
              .with_columns(split_expr("timestamp", sp).alias("s")))
    ons_all = (pl.read_parquet(o / "onsets.parquet").filter(pl.col("entity_type") == "system")
               .select("onset_id", "ts", "end_ts", "split").sort("ts"))
    lines = pl.read_parquet(o / "correlation/incident_lines.parquet")
    rows = []
    for part in ("all", "test"):
        m_ = meta if part == "all" else meta.filter(pl.col("split") == "test")
        ons = ons_all if part == "all" else ons_all.filter(pl.col("split") == "test")
        if m_.height == 0 or ons.height == 0:
            continue
        al = lines.join(m_.select("incident_id"), on="incident_id").join(alerts, on="line_id").sort("timestamp")
        o_ = (al.join_asof(ons.select("onset_id", "ts", "end_ts"), left_on="timestamp", right_on="ts",
                           strategy="backward").filter(pl.col("timestamp") <= pl.col("end_ts")))
        per_on = o_.group_by("onset_id").agg(pl.col("incident_id").n_unique().alias("k"))
        truth = (al.sort("timestamp", "line_id").group_by("incident_id", maintain_order=True)
                 .agg(pl.col("rack").drop_nulls().first().alias("t_rack"), pl.col("event_id").first().alias("t_evt")))
        m = m_.join(truth, on="incident_id")
        mr = m.filter(pl.col("t_rack").is_not_null())
        mm = mr.filter(pl.col("n_racks") > 1)
        days = max((m_["start"].max() - m_["start"].min()).total_seconds() / 86400, 1e-9)
        rows.append({
            "part": "whole log" if part == "all" else "test split",
            "incidents": m_.height,
            "alert bursts detected": per_on.height / ons.height,
            "incidents per alert burst": per_on["k"].mean(),
            "incidents with no labelled alert, per day": (m_.height - al["incident_id"].n_unique()) / days,
            "root-cause rack correct": (mr["p_rack"] == mr["t_rack"]).mean(),
            "... on multi-rack incidents": (mm["p_rack"] == mm["t_rack"]).mean() if mm.height else np.nan,
            "root-cause event type correct": (m["p_evt"] == m["t_evt"]).mean(),
        })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Computing the escalation check...")
def escalation(out: str, threshold: float) -> dict:
    """Test incidents NOT yet severe at minute 5: does the score tell which become severe?"""
    _, fc = forecast(out)
    t = incident_truth(out).to_pandas()
    d = fc.merge(t[["incident_id", "alerts", "alerts_first_5min"]], on="incident_id")
    d = d[d["split"] == "test"]
    d["severe"] = d["alerts"] >= threshold
    sub = d[d["alerts_first_5min"] < threshold]
    res = {"test_incidents": len(d), "severe": int(d["severe"].sum()),
           "already_severe_at_5min": int((d["severe"] & (d["alerts_first_5min"] >= threshold)).sum()),
           "not_yet_severe": len(sub), "became_severe": int(sub["severe"].sum())}
    if sub["severe"].nunique() == 2:
        res["auc"] = roc_auc_score(sub["severe"], sub["risk_score"])
    for name, tiers in (("High", {"High"}), ("High+Medium", {"High", "Medium"})):
        flag = sub["tier"].isin(tiers)
        tp = int((flag & sub["severe"]).sum())
        res[name] = {"flagged": int(flag.sum()), "correct": tp,
                     "precision": tp / flag.sum() if flag.sum() else 0.0,
                     "recall": tp / sub["severe"].sum() if sub["severe"].sum() else 0.0}
    return res
