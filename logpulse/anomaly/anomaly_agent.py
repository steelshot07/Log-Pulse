"""Stage 2 Anomaly Agent: robust time-window baseline modeling, spike discrimination, and evidence extraction."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from langchain_core.tools import tool

from .schemas import (
    AnomalyEvidence,
    AnomalyRequest,
    AnomalyResult,
    EarlyWarningSignal,
    RareCriticalPattern,
)


def _parse_window_delta(window_size: str) -> timedelta:
    """Convert Polars duration strings like '5m', '1m', '1h', '30s' to timedelta."""
    s = window_size.strip().lower()
    if s.endswith("m"):
        return timedelta(minutes=int(s[:-1]))
    if s.endswith("h"):
        return timedelta(hours=int(s[:-1]))
    if s.endswith("s"):
        return timedelta(seconds=int(s[:-1]))
    return timedelta(minutes=5)


def _robust_z_scores(values: np.ndarray, rolling_windows: int, floor: float,
                     ref_mask: np.ndarray | None = None) -> np.ndarray:
    """Compute robust Z-scores using rolling median baseline and MAD-with-floor scale.

    The global median and MAD come only from the reference windows (`ref_mask`, the train split),
    so a window's score never depends on later data.
    """
    n = len(values)
    if n == 0:
        return values.astype(float)

    ref = values[ref_mask] if ref_mask is not None and ref_mask.any() else values
    global_med = float(np.median(ref))
    mad = float(np.median(np.abs(ref - global_med)))
    robust_sigma = max(1.4826 * mad, floor)

    # Rolling trailing median (excludes current point via shift-1 when possible)
    s = pl.Series("v", values, dtype=pl.Float64)
    roll_med = (
        s.shift(1)
        .rolling_median(window_size=max(3, rolling_windows), min_samples=1)
        .fill_null(global_med)
        .to_numpy()
    )
    baseline = np.maximum(roll_med, global_med)
    return (values - baseline) / robust_sigma


class AnomalyAgent:
    """Stage 2 agent that detects early warnings and anomalies while filtering benign spikes."""

    name: str = "anomaly_agent"
    description: str = (
        "Computes time-window baselines from parsed_logs.parquet, separates benign volume "
        "spikes from real error/rarity anomalies, extracts log evidence, and validates against known alerts."
    )

    def run(self, request: AnomalyRequest) -> AnomalyResult:
        """Analyze parsed_logs.parquet and persist anomaly windows, evidence, and validation metrics."""
        t0 = time.perf_counter()
        parquet_path = Path(request.parsed_parquet_path)
        if not parquet_path.exists():
            raise FileNotFoundError(f"Parsed parquet not found: {parquet_path}")

        out_dir = Path(request.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        windows_parquet_path = out_dir / "anomaly_windows.parquet"
        anomalies_json_path = out_dir / "anomaly_evidence.json"
        summary_path = out_dir / "anomaly_summary.json"

        lf = pl.scan_parquet(parquet_path).filter(pl.col("timestamp").is_not_null())
        lf_win = lf.with_columns(
            pl.col("timestamp").dt.truncate(request.window_size).alias("window_start")
        )

        # Aggregate main window metrics in one streaming pass
        win_df = (
            lf_win.group_by("window_start")
            .agg(
                [
                    pl.len().alias("total_events"),
                    (pl.col("severity_rank") >= 40).sum().alias("error_events"),
                    (pl.col("severity_rank") >= 60).sum().alias("fatal_events"),
                    (pl.col("severity_rank") == 30).sum().alias("warning_events"),
                    pl.col("service").n_unique().alias("unique_services"),
                    pl.col("resource").n_unique().alias("unique_resources"),
                    pl.col("event_id").n_unique().alias("unique_templates"),
                    pl.col("is_alert").sum().alias("ground_truth_alerts"),
                ]
            )
            .sort("window_start")
            .collect()
        )

        n_windows = win_df.height
        if n_windows == 0:
            raise ValueError("No timestamped log records found in parsed parquet.")

        # Compute rarity-weighted critical score per window using template IDF * severity
        tpl_win_df = (
            lf_win.filter(pl.col("severity_rank") >= 40)
            .group_by(["window_start", "event_id"])
            .agg(
                [
                    pl.len().alias("n_occ"),
                    pl.col("severity_rank").max().alias("max_sev"),
                ]
            )
            .collect()
        )

        # Reference (train) windows for global statistics: only the past, never the future.
        if request.baseline_until:
            cutoff = datetime.fromisoformat(request.baseline_until)
            ref_mask = (win_df["window_start"] < cutoff).to_numpy()
        else:
            cutoff, ref_mask = None, np.ones(n_windows, dtype=bool)
        n_ref = int(ref_mask.sum()) or n_windows

        if tpl_win_df.height > 0:
            ref_tpl = tpl_win_df if cutoff is None else tpl_win_df.filter(pl.col("window_start") < cutoff)
            doc_freq_df = ref_tpl.group_by("event_id").agg(
                pl.len().alias("doc_freq")
            )
            rarity_df = (
                tpl_win_df.join(doc_freq_df, on="event_id", how="left")
                .with_columns(pl.col("doc_freq").fill_null(0))   # unseen in train -> maximum rarity
                .with_columns(
                    (
                        ((n_ref + 1.0) / (pl.col("doc_freq") + 1.0)).log()
                        * (pl.col("max_sev").cast(pl.Float64) / 20.0)
                        * (pl.col("n_occ").cast(pl.Float64) + 1.0).log()
                    ).alias("tpl_rarity_score")
                )
                .group_by("window_start")
                .agg(pl.col("tpl_rarity_score").sum().alias("rarity_critical_score"))
            )
            win_df = win_df.join(rarity_df, on="window_start", how="left").with_columns(
                pl.col("rarity_critical_score").fill_null(0.0)
            )
        else:
            win_df = win_df.with_columns(pl.lit(0.0).alias("rarity_critical_score"))

        win_df = win_df.with_columns(
            (pl.col("error_events") / pl.col("total_events").cast(pl.Float64)).alias("error_rate")
        )

        # Robust Z-score baselines
        total_arr = win_df["total_events"].to_numpy().astype(float)
        error_arr = win_df["error_events"].to_numpy().astype(float)
        fatal_arr = win_df["fatal_events"].to_numpy().astype(float)
        rate_arr = win_df["error_rate"].to_numpy().astype(float)
        rarity_arr = win_df["rarity_critical_score"].to_numpy().astype(float)

        volume_z = _robust_z_scores(total_arr, request.rolling_windows, floor=10.0, ref_mask=ref_mask)
        error_z = _robust_z_scores(error_arr, request.rolling_windows, floor=2.0, ref_mask=ref_mask)
        rate_z = _robust_z_scores(rate_arr, request.rolling_windows, floor=0.05, ref_mask=ref_mask)
        rarity_z = _robust_z_scores(rarity_arr, request.rolling_windows, floor=2.0, ref_mask=ref_mask)

        anomaly_score = (
            0.45 * np.maximum(0.0, error_z)
            + 0.30 * np.maximum(0.0, rate_z)
            + 0.25 * np.maximum(0.0, rarity_z)
        )

        # Classify each window while separating benign volume spikes from real anomalies
        classifications: list[str] = []
        min_err = request.min_error_events
        warn_err = max(1, min_err // 2)
        for i in range(n_windows):
            errs = int(error_arr[i])
            fatals = int(fatal_arr[i])
            rate = float(rate_arr[i])
            score = float(anomaly_score[i])

            if (
                volume_z[i] >= request.anomaly_z_threshold
                and errs < min_err
                and rate < 0.05
                and fatals == 0
            ):
                classifications.append("benign_volume_spike")
            elif errs >= min_err and (
                score >= request.anomaly_z_threshold
                or (fatals >= 5 and rarity_z[i] >= request.anomaly_z_threshold)
            ):
                classifications.append("anomaly")
            elif errs >= warn_err and (
                score >= request.warning_z_threshold
                or rate_z[i] >= request.warning_z_threshold
                or rarity_z[i] >= request.warning_z_threshold
            ):
                classifications.append("early_warning")
            else:
                classifications.append("normal")

        delta = _parse_window_delta(request.window_size)
        win_df = win_df.with_columns(
            [
                (pl.col("window_start") + delta).alias("window_end"),
                pl.Series("error_z", np.round(error_z, 3)),
                pl.Series("rate_z", np.round(rate_z, 3)),
                pl.Series("rarity_z", np.round(rarity_z, 3)),
                pl.Series("volume_z", np.round(volume_z, 3)),
                pl.Series("anomaly_score", np.round(anomaly_score, 3)),
                pl.Series("classification", classifications),
            ]
        )
        win_df.write_parquet(windows_parquet_path, compression="snappy")

        # Extract concrete log evidence for top anomalous windows, precursors, cascades, rare templates & benign spikes
        flagged_df = (
            win_df.filter(pl.col("classification").is_in(["anomaly", "early_warning"]))
            .sort("anomaly_score", descending=True)
            .head(request.top_k_evidence)
        )
        top_evidence = self._extract_evidence(lf_win, flagged_df)
        anomalies_json_path.write_text(
            json.dumps([e.model_dump() for e in top_evidence], indent=2),
            encoding="utf-8",
        )

        precursor_count, early_warnings = self._extract_early_warnings(lf_win, win_df)
        multi_service = self._extract_multi_service_patterns(lf_win, win_df)
        rare_patterns = self._extract_rare_critical_patterns(lf)

        benign_df = (
            win_df.filter(pl.col("classification") == "benign_volume_spike")
            .sort("volume_z", descending=True)
            .head(10)
        )
        benign_examples = self._extract_evidence(lf_win, benign_df, min_severity=0)

        # Post-hoc validation against ground-truth alert labels (never used during detection)
        validation_metrics = self._compute_validation_metrics(win_df)

        n_anom = sum(1 for c in classifications if c == "anomaly")
        n_warn = sum(1 for c in classifications if c == "early_warning")
        n_benign = sum(1 for c in classifications if c == "benign_volume_spike")

        result = AnomalyResult(
            parsed_parquet_path=str(parquet_path),
            window_size=request.window_size,
            windows_parquet_path=str(windows_parquet_path),
            anomalies_json_path=str(anomalies_json_path),
            summary_path=str(summary_path),
            total_windows=n_windows,
            anomaly_windows=n_anom,
            early_warning_windows=n_warn,
            benign_volume_spikes=n_benign,
            baseline_median_events_per_window=float(np.median(total_arr)),
            baseline_median_error_rate=round(float(np.median(rate_arr)), 6),
            elapsed_seconds=round(time.perf_counter() - t0, 3),
            validation_metrics=validation_metrics,
            top_anomalies=top_evidence,
            precursor_windows_count=precursor_count,
            early_warning_signals=early_warnings,
            multi_service_patterns=multi_service,
            rare_critical_patterns=rare_patterns,
            benign_spike_examples=benign_examples,
        )
        summary_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        return result

    def _extract_early_warnings(
        self,
        lf_win: pl.LazyFrame,
        win_df: pl.DataFrame,
        lookahead_minutes: int = 30,
        top_k: int = 20,
    ) -> tuple[int, list[EarlyWarningSignal]]:
        """Link early_warning windows that precede anomalies or alerts within lookahead_minutes."""
        rows = win_df.to_dicts()
        warn_rows = [r for r in rows if r["classification"] == "early_warning"]
        if not warn_rows:
            return 0, []

        # Escalation targets come from the detector itself; labels are never read here.
        target_rows = [r for r in rows if r["classification"] == "anomaly"]
        max_delta = timedelta(minutes=lookahead_minutes)

        linked: list[tuple[dict[str, Any], dict[str, Any] | None, int | None]] = []
        t_idx = 0
        precursor_count = 0
        for w in warn_rows:
            ws = w["window_start"]
            while t_idx < len(target_rows) and target_rows[t_idx]["window_start"] <= ws:
                t_idx += 1
            match: dict[str, Any] | None = None
            lead_min: int | None = None
            if t_idx < len(target_rows):
                cand = target_rows[t_idx]
                diff = cand["window_start"] - ws
                if timedelta(0) < diff <= max_delta:
                    match = cand
                    lead_min = int(round(diff.total_seconds() / 60.0))
                    precursor_count += 1
            linked.append((w, match, lead_min))

        linked.sort(
            key=lambda item: (item[1] is not None, float(item[0]["anomaly_score"])),
            reverse=True,
        )
        chosen = linked[:top_k]

        warn_evidence = self._extract_evidence(
            lf_win, pl.DataFrame([c[0] for c in chosen])
        )
        esc_targets = [c[1] for c in chosen if c[1] is not None]
        esc_map: dict[str, AnomalyEvidence] = {}
        if esc_targets:
            unique_esc = list({r["window_start"]: r for r in esc_targets}.values())
            for ev in self._extract_evidence(lf_win, pl.DataFrame(unique_esc)):
                esc_map[ev.window_start] = ev

        signals: list[EarlyWarningSignal] = []
        for (w, match, lead_min), wev in zip(chosen, warn_evidence):
            esc_ev = esc_map.get(match["window_start"].isoformat()) if match else None
            signals.append(
                EarlyWarningSignal(
                    warning_window_start=wev.window_start,
                    warning_window_end=wev.window_end,
                    anomaly_score=wev.anomaly_score,
                    rate_z=wev.rate_z,
                    rarity_z=wev.rarity_z,
                    error_events=int(w["error_events"]),
                    warning_events=int(w["warning_events"]),
                    top_services=wev.top_services,
                    top_templates=wev.top_templates,
                    sample_logs=wev.sample_logs,
                    precedes_anomaly=match is not None,
                    lead_time_minutes=lead_min,
                    escalated_window_start=esc_ev.window_start if esc_ev else None,
                    escalated_score=esc_ev.anomaly_score if esc_ev else None,
                    escalated_sample_logs=esc_ev.sample_logs if esc_ev else [],
                )
            )
        return precursor_count, signals

    def _extract_multi_service_patterns(
        self,
        lf_win: pl.LazyFrame,
        win_df: pl.DataFrame,
        top_k: int = 15,
    ) -> list[AnomalyEvidence]:
        """Extract flagged windows involving multi-service error cascades."""
        flagged = win_df.filter(pl.col("classification").is_in(["anomaly", "early_warning"]))
        multi = flagged.filter(pl.col("unique_services") >= 3)
        if multi.height == 0:
            multi = flagged.filter(pl.col("unique_services") >= 2)
        if multi.height == 0:
            return []
        multi = multi.sort(["unique_services", "anomaly_score"], descending=[True, True]).head(top_k)
        return self._extract_evidence(lf_win, multi)

    def _extract_rare_critical_patterns(
        self,
        lf: pl.LazyFrame,
        max_occurrences: int = 5,
        top_k: int = 25,
    ) -> list[RareCriticalPattern]:
        """Identify rare ERROR/SEVERE/FATAL/FAILURE templates with concrete sample logs."""
        rare_df = (
            lf.filter(pl.col("severity_rank") >= 40)
            .group_by("event_id")
            .agg(
                [
                    pl.len().alias("occurrences"),
                    pl.col("event_template").first().alias("template"),
                    pl.col("service").first().alias("service"),
                    pl.col("level").first().alias("level"),
                    pl.col("severity_rank").max().alias("max_sev"),
                ]
            )
            .filter(pl.col("occurrences") <= max_occurrences)
            .sort(["max_sev", "occurrences"], descending=[True, False])
            .head(top_k)
            .collect()
        )
        if rare_df.height == 0:
            return []

        ids = rare_df["event_id"].to_list()
        samples_df = (
            lf.filter(pl.col("event_id").is_in(ids) & (pl.col("severity_rank") >= 40))
            .select(["event_id", "line_id", "timestamp", "service", "level", "resource", "message"])
            .collect()
        )

        patterns: list[RareCriticalPattern] = []
        for row in rare_df.iter_rows(named=True):
            eid = row["event_id"]
            sub = samples_df.filter(pl.col("event_id") == eid).head(2)
            logs = [
                {
                    "line_id": s["line_id"],
                    "timestamp": s["timestamp"].isoformat() if s["timestamp"] else None,
                    "service": s["service"],
                    "level": s["level"],
                    "resource": s["resource"],
                    "event_id": eid,
                    "message": s["message"][:220],
                }
                for s in sub.iter_rows(named=True)
            ]
            patterns.append(
                RareCriticalPattern(
                    event_id=eid,
                    template=row["template"],
                    service=row["service"],
                    level=row["level"],
                    occurrences=int(row["occurrences"]),
                    sample_logs=logs,
                )
            )
        return patterns

    def _extract_evidence(
        self,
        lf_win: pl.LazyFrame,
        flagged_df: pl.DataFrame,
        min_severity: int = 30,
    ) -> list[AnomalyEvidence]:
        if flagged_df.height == 0:
            return []

        target_starts = flagged_df["window_start"].to_list()
        sub_df = (
            lf_win.filter(
                pl.col("window_start").is_in(target_starts)
                & (pl.col("severity_rank") >= min_severity)
            )
            .select(
                [
                    "window_start",
                    "line_id",
                    "timestamp",
                    "service",
                    "rack",
                    "resource",
                    "level",
                    "severity_rank",
                    "event_id",
                    "event_template",
                    "message",
                ]
            )
            .collect()
        )

        evidences: list[AnomalyEvidence] = []
        for row in flagged_df.iter_rows(named=True):
            ws = row["window_start"]
            w_sub = sub_df.filter(pl.col("window_start") == ws)

            top_services = (
                w_sub.group_by("service")
                .len()
                .sort("len", descending=True)
                .head(5)["service"]
                .to_list()
            )
            top_racks = (
                w_sub.filter(pl.col("rack").is_not_null())
                .group_by("rack")
                .len()
                .sort("len", descending=True)
                .head(5)["rack"]
                .to_list()
            )
            top_tpl_df = (
                w_sub.group_by(["event_id", "event_template"])
                .len()
                .sort("len", descending=True)
                .head(5)
            )
            top_event_ids = top_tpl_df["event_id"].to_list()
            top_templates = top_tpl_df["event_template"].to_list()

            samples_df = w_sub.sort(["severity_rank", "timestamp"], descending=[True, False]).head(3)
            sample_logs = [
                {
                    "line_id": s["line_id"],
                    "timestamp": s["timestamp"].isoformat() if s["timestamp"] else None,
                    "service": s["service"],
                    "level": s["level"],
                    "resource": s["resource"],
                    "event_id": s["event_id"],
                    "message": s["message"][:220],
                }
                for s in samples_df.iter_rows(named=True)
            ]

            evidences.append(
                AnomalyEvidence(
                    window_start=ws.isoformat(),
                    window_end=row["window_end"].isoformat(),
                    classification=row["classification"],
                    anomaly_score=float(row["anomaly_score"]),
                    total_events=int(row["total_events"]),
                    error_events=int(row["error_events"]),
                    fatal_events=int(row["fatal_events"]),
                    error_rate=round(float(row["error_rate"]), 4),
                    error_z=float(row.get("error_z", 0.0)),
                    rate_z=float(row.get("rate_z", 0.0)),
                    rarity_z=float(row.get("rarity_z", 0.0)),
                    volume_z=float(row.get("volume_z", 0.0)),
                    ground_truth_alerts=int(row.get("ground_truth_alerts", 0)),
                    unique_services=int(row.get("unique_services", 1)),
                    top_services=top_services,
                    top_racks=top_racks,
                    top_event_ids=top_event_ids,
                    top_templates=top_templates,
                    sample_logs=sample_logs,
                )
            )
        return evidences

    @staticmethod
    def _compute_validation_metrics(win_df: pl.DataFrame) -> dict[str, Any]:
        total_alert_events = int(win_df["ground_truth_alerts"].sum())
        if total_alert_events == 0:
            return {"ground_truth_available": False}

        alert_win = win_df["ground_truth_alerts"] > 0
        pred_flagged = win_df["classification"].is_in(["anomaly", "early_warning"])

        tp = int((alert_win & pred_flagged).sum())
        fp = int((~alert_win & pred_flagged).sum())
        fn = int((alert_win & ~pred_flagged).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        captured_alert_events = int(
            win_df.filter(pred_flagged)["ground_truth_alerts"].sum()
        )
        alert_event_recall = captured_alert_events / total_alert_events

        return {
            "ground_truth_available": True,
            "alert_windows": int(alert_win.sum()),
            "flagged_windows": int(pred_flagged.sum()),
            "true_positive_windows": tp,
            "window_precision": round(precision, 4),
            "window_recall": round(recall, 4),
            "window_f1": round(f1, 4),
            "alert_events_captured": captured_alert_events,
            "total_alert_events": total_alert_events,
            "alert_event_recall": round(alert_event_recall, 4),
        }

    def as_langgraph_node(self) -> Callable[[dict[str, Any]], dict[str, Any]]:
        """Return a LangGraph-compatible node function for Stage 2."""

        def _node(state: dict[str, Any]) -> dict[str, Any]:
            req = state.get("anomaly_request")
            if isinstance(req, dict):
                anom_req = AnomalyRequest(**req)
            elif isinstance(req, AnomalyRequest):
                anom_req = req
            else:
                anom_req = AnomalyRequest(
                    parsed_parquet_path=state["parsed_parquet_path"],
                    output_dir=state.get("anomaly_output_dir", "artifacts/anomalies"),
                    window_size=state.get("window_size", "5m"),
                )
            result = self.run(anom_req)
            return {
                "anomaly_result": result.model_dump(),
                "windows_parquet_path": result.windows_parquet_path,
            }

        return _node

    def as_langchain_tools(self) -> list[Any]:
        """Expose anomaly detection as a LangChain tool."""
        agent = self

        @tool("detect_anomalies")
        def detect_anomalies_tool(
            parsed_parquet_path: str,
            output_dir: str = "artifacts/anomalies",
            window_size: str = "5m",
        ) -> str:
            """Detect anomalous time windows and extract log evidence from parsed_logs.parquet."""
            req = AnomalyRequest(
                parsed_parquet_path=parsed_parquet_path,
                output_dir=output_dir,
                window_size=window_size,
            )
            return agent.run(req).model_dump_json(indent=2)

        return [detect_anomalies_tool]
