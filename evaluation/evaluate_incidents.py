"""
evaluate_incidents.py - check correlation incidents against the labelled alerts.

Works on any incidents.json with start_time, end_time and root_cause.event_id
(the LogPulse correlation agent, or another agent for comparison).

    python evaluation/evaluate_incidents.py --logs out_full/anomaly/parsed_logs.parquet \
        --incidents out_full/correlation/incidents.json [--compare other/incidents.json]

Metrics
  coverage        labelled alert episodes (alerts separated by > episode_gap minutes) that
                  fall inside some incident
  purity          incidents that contain at least one labelled alert line
  root = 1st alert  in incidents containing alerts, the root cause has the same event type
                    as the first labelled alert line
  reduction       labelled alert lines per incident that contains alerts
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np
import polars as pl


def evaluate(incidents: list[dict], alerts: pl.DataFrame, lookback_min: float, episode_gap_min: float) -> dict:
    ts = alerts["timestamp"].to_numpy()
    ev = alerts["event_id"].to_numpy()
    lb = np.timedelta64(int(lookback_min * 60), "s")
    with_alerts = root_match = 0
    for inc in incidents:
        s = np.datetime64(inc["start_time"]) - lb
        e = np.datetime64(inc["end_time"])
        lo, hi = np.searchsorted(ts, s), np.searchsorted(ts, e, side="right")
        if hi > lo:
            with_alerts += 1
            root_match += int(ev[lo] == inc["root_cause"]["event_id"])

    w = np.unique(ts.astype("datetime64[m]"))
    starts = w[np.r_[True, np.diff(w) / np.timedelta64(1, "m") > episode_gap_min]]
    spans = sorted((np.datetime64(i["start_time"]) - lb, np.datetime64(i["end_time"])) for i in incidents)
    S = np.array([a for a, _ in spans], dtype="datetime64[us]")
    E = np.maximum.accumulate(np.array([b for _, b in spans], dtype="datetime64[us]"))
    k = np.searchsorted(S, starts.astype("datetime64[us]"), side="right") - 1
    covered = int(((k >= 0) & (E[np.maximum(k, 0)] >= starts.astype("datetime64[us]"))).sum())
    n = len(incidents)
    return {
        "incidents": n,
        "coverage": covered / max(len(starts), 1),
        "alert_episodes": len(starts),
        "purity": with_alerts / max(n, 1),
        "incidents_with_alerts": with_alerts,
        "root_equals_first_alert": root_match / max(with_alerts, 1),
        "alert_lines_per_incident": len(ts) / max(with_alerts, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True, help="anomaly-schema parsed_logs.parquet (has is_alert)")
    ap.add_argument("--incidents", required=True)
    ap.add_argument("--compare", default=None, help="another incidents.json to compare against")
    ap.add_argument("--lookback", type=float, default=5.0, help="minutes before an incident still counted")
    ap.add_argument("--episode-gap", type=float, default=15.0)
    args = ap.parse_args()

    alerts = (pl.read_parquet(args.logs, columns=["timestamp", "event_id", "is_alert"])
              .filter(pl.col("is_alert") & pl.col("timestamp").is_not_null()).sort("timestamp"))
    runs = {"this agent": json.load(open(args.incidents))}
    if args.compare:
        runs["comparison"] = json.load(open(args.compare))

    rows = {name: evaluate(inc, alerts, args.lookback, args.episode_gap) for name, inc in runs.items()}
    print(f"{'':<34}" + "".join(f"{n:>16}" for n in rows))
    for key, label, fmt in [("incidents", "incidents", "{:,}"),
                            ("coverage", "alert episodes covered", "{:.1%}"),
                            ("purity", "incidents containing alerts", "{:.1%}"),
                            ("root_equals_first_alert", "root cause = first alert's event", "{:.1%}"),
                            ("alert_lines_per_incident", "alert lines per real incident", "{:,.0f}")]:
        print(f"{label:<34}" + "".join(f"{fmt.format(r[key]):>16}" for r in rows.values()))
    first = runs["this agent"]
    if first and "scope" in first[0]:
        print("\nscope:", dict(Counter(i["scope"] for i in first).most_common()))


if __name__ == "__main__":
    main()
