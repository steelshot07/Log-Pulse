"""
system_risk.py - a weak, forward-looking "current system risk" gauge: Elevated / Guarded / Normal.

Question: will a new incident start in the next `horizon_minutes`?
Every hour t it looks back only at incidents that were already rated (start + first window <= t):

    recent_24h        incidents in the last 24 h
    recent_high_24h   of those, rated High
    minutes_since     minutes since the latest incident started (capped at 7 days)

A logistic regression is trained on the train+val hours, levels are cut at train+val score quantiles, and the test
hours are scored once. On BGL this signal is weak (failures arrive without warning); the evaluation says so.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from logpulse.anomaly.foundation import holdout_expr, split_expr

FEATURES = ["recent_24h", "recent_high_24h", "minutes_since"]
LEVELS = ("Elevated", "Guarded", "Normal")


def hourly_signals(starts: list, tiers: list[str], t0, t1, window_minutes: int, horizon_minutes: int) -> pl.DataFrame:
    """One row per hour: past-only signals and the target (an incident starts in (t, t + horizon])."""
    s = np.array(starts, dtype="datetime64[us]")
    known = s + np.timedelta64(window_minutes, "m")           # an incident is "known" once its first window is over
    order = np.argsort(known)
    known_sorted, high_sorted = known[order], np.cumsum(np.array([t == "High" for t in tiers])[order])
    start_sorted = np.sort(s)
    grid = np.arange(np.datetime64(t0, "h"), np.datetime64(t1, "h") + 1, np.timedelta64(1, "h")).astype("datetime64[us]")
    hi = np.searchsorted(known_sorted, grid, side="right")                      # known by t
    lo = np.searchsorted(known_sorted, grid - np.timedelta64(24, "h"), side="right")
    hc = np.r_[0, high_sorted]
    last = np.where(hi > 0, (grid - known_sorted[np.maximum(hi - 1, 0)] + np.timedelta64(window_minutes, "m"))
                    .astype("timedelta64[m]").astype(float), 7 * 24 * 60)
    nxt = np.searchsorted(start_sorted, grid, side="right")
    nxt_t = np.where(nxt < len(start_sorted), start_sorted[np.minimum(nxt, len(start_sorted) - 1)], np.datetime64("NaT"))
    y = (~np.isnat(nxt_t)) & (nxt_t <= grid + np.timedelta64(horizon_minutes, "m"))
    return pl.DataFrame({"time": grid, "recent_24h": (hi - lo).astype(float), "recent_high_24h": (hc[hi] - hc[lo]).astype(float),
                         "minutes_since": np.minimum(last, 7 * 24 * 60), "incident_next": y.astype(int)})


def system_risk(records: list[dict[str, Any]], splits: dict[str, Any], window_minutes: int, horizon_minutes: int) -> dict[str, Any]:
    if len(records) < 10:
        return {"available": False, "reason": "too few incidents"}
    starts = [np.datetime64(r["start"]) for r in records]
    tiers = [r["risk_tier"] for r in records]
    t0, t1 = min(starts), max(np.datetime64(r["end"]) for r in records)
    h = hourly_signals(starts, tiers, t0, t1, window_minutes, horizon_minutes)
    h = h.with_columns(pl.col("time").cast(pl.Datetime("us"))).with_columns(
        split_expr("time", splits).alias("split"), holdout_expr("time", splits).alias("is_holdout"))
    X = lambda df: np.log1p(df.select(FEATURES).to_numpy())  # noqa: E731
    dev = h.filter(pl.col("split").is_in(["train", "val"]))
    if dev["incident_next"].n_unique() < 2:
        return {"available": False, "reason": "no variation in train+val"}
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    model.fit(X(dev), dev["incident_next"].to_numpy())
    h = h.with_columns(pl.Series("score", model.predict_proba(X(h))[:, 1]))
    d = h.filter(pl.col("split").is_in(["train", "val"]))["score"].to_numpy()
    elevated, guarded = float(np.quantile(d, 0.8)), float(np.quantile(d, 0.5))
    h = h.with_columns(pl.when(pl.col("score") >= elevated).then(pl.lit("Elevated"))
                         .when(pl.col("score") >= guarded).then(pl.lit("Guarded")).otherwise(pl.lit("Normal")).alias("level"))

    def evaluate(df: pl.DataFrame) -> dict[str, Any]:
        y, s = df["incident_next"].to_numpy(), df["score"].to_numpy()
        base = float(y.mean()) if len(y) else 0.0
        by = {lv: {"hours": int((df["level"] == lv).sum()),
                   "incident_rate": round(float(y[(df["level"] == lv).to_numpy()].mean()), 3) if (df["level"] == lv).any() else None}
              for lv in LEVELS}
        for v in by.values():
            v["lift"] = round(v["incident_rate"] / base, 2) if v["incident_rate"] is not None and base else None
        both = 0 < y.sum() < len(y)
        return {"hours": len(y), "base_rate": round(base, 3),
                "auc": round(float(roc_auc_score(y, s)), 3) if both else None,
                "average_precision": round(float(average_precision_score(y, s)), 3) if both else None, "levels": by}

    coef = dict(zip(FEATURES, np.round(model[-1].coef_[0], 3).tolist()))
    latest = h.sort("time").row(-1, named=True)
    return {
        "available": True,
        "question": f"Will a new incident start in the next {horizon_minutes} minutes?",
        "method": "Hourly; logistic regression on past-only signals (incidents in the last 24 h, High-rated ones, "
                  "minutes since the last incident); trained on train+val hours; levels at the 80th / 50th "
                  "percentile of train+val scores.",
        "coefficients": coef,
        "cutoffs": {"elevated": round(elevated, 4), "guarded": round(guarded, 4)},
        "evaluation": {"test": evaluate(h.filter(pl.col("split") == "test")),
                       "holdout": evaluate(h.filter(pl.col("is_holdout")))},
        "honesty": "Weak signal: BGL failures mostly arrive without warning. Use as background context, never to page.",
        "latest": {"time": str(latest["time"]), "level": latest["level"], "score": round(latest["score"], 4),
                   **{f: latest[f] for f in FEATURES}},
        "series": [{"time": str(r["time"]), "level": r["level"], "score": round(r["score"], 4), "split": r["split"],
                    **{f: r[f] for f in FEATURES}} for r in h.iter_rows(named=True)],
    }
