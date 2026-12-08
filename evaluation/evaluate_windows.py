"""
evaluate_windows.py - honest evaluation of the anomaly agent's output (anomaly_windows.parquet).

Separates two very different claims:
  1. DETECTION   - does a flagged window contain labelled alerts? (same window)
  2. PREDICTION  - in a QUIET window (no alert in the previous hour), does a flag mean an alert
                   STARTS soon? Compared with the base rate, on the whole timeline and on the
                   last 20% (the same held-out period used for the ML experiments).

    python evaluation/evaluate_windows.py --windows out_full/anomaly/anomaly_windows.parquet
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def next_alert_within(times: np.ndarray, alert_times: np.ndarray, minutes: int) -> np.ndarray:
    idx = np.searchsorted(alert_times, times, side="right")
    has = idx < len(alert_times)
    nxt = alert_times[np.minimum(idx, max(len(alert_times) - 1, 0))]
    return has & ((nxt - times) / np.timedelta64(1, "m") <= minutes)


def quiet_mask(times: np.ndarray, alert_times: np.ndarray, quiet_minutes: int) -> np.ndarray:
    idx = np.searchsorted(alert_times, times, side="right") - 1
    has = idx >= 0
    prv = alert_times[np.maximum(idx, 0)]
    return ~(has & ((times - prv) / np.timedelta64(1, "m") <= quiet_minutes))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, help="anomaly_windows.parquet from the anomaly agent")
    ap.add_argument("--quiet", type=int, default=60, help="minutes without alerts before a window counts as quiet")
    ap.add_argument("--test-frac", type=float, default=0.2, help="held-out final share of the timeline")
    args = ap.parse_args()

    w = pd.read_parquet(args.windows).sort_values("window_start")
    times = w["window_start"].to_numpy()
    alert = w["ground_truth_alerts"].to_numpy() > 0
    alert_times = times[alert]
    cls = w["classification"].to_numpy()
    score = w["anomaly_score"].to_numpy()
    flags = {"anomaly": cls == "anomaly", "early_warning": cls == "early_warning",
             "any flag": np.isin(cls, ["anomaly", "early_warning"])}

    print(f"{len(w):,} windows, {alert.sum():,} contain labelled alerts\n")
    print("1. DETECTION (flagged window contains alerts)")
    for name, m in flags.items():
        print(f"   {name:<14} {m.sum():>6,} windows | {alert[m].mean():6.1%} contain alerts | "
              f"recall {(m & alert).sum() / max(alert.sum(), 1):6.1%}")

    quiet = quiet_mask(times, alert_times, args.quiet)
    t0, t1 = times.min(), times.max()
    test = times >= t0 + (t1 - t0) * (1 - args.test_frac)
    print(f"\n2. PREDICTION (quiet windows: no alert in previous {args.quiet} min)")
    for horizon in (30, 60):
        y = next_alert_within(times, alert_times, horizon)
        for period, pm in (("whole timeline", np.ones(len(w), bool)), ("held-out test", test)):
            m0 = quiet & pm
            base = y[m0].mean()
            auc = roc_auc_score(y[m0], score[m0]) if 0 < y[m0].sum() < m0.sum() else float("nan")
            print(f"   alert within {horizon} min, {period:<15} base rate {base:5.1%} | "
                  f"anomaly_score ROC-AUC {auc:.3f}")
            for name, m in flags.items():
                mm = m & m0
                if mm.sum():
                    print(f"      {name:<14} precision {y[mm].mean():5.1%}  lift x{y[mm].mean() / base:4.2f}  (n={mm.sum():,})")
    print("\nROC-AUC near 0.5 and lift near x1.0 on the held-out period mean no real predictive signal.")


if __name__ == "__main__":
    main()
