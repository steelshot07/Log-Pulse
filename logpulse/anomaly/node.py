"""
node.py - wraps the AnomalyAgent and the W1 foundation as one LogPulse pipeline node ("detect").

Reads `parsed_path` (the parser's bgl_structured.parquet), converts it with the vectorised adapter, computes the
time splits, runs the AnomalyAgent with train-only baselines, then builds the W1 outputs:
splits.json, template_flags.parquet, onsets.parquet (labels), entity_windows.parquet, anomaly_events.parquet.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from logpulse.anomaly.adapter import to_anomaly_input
from logpulse.anomaly.anomaly_agent import AnomalyAgent
from logpulse.anomaly.entity import anomaly_events, entity_windows, line_table
from logpulse.anomaly.foundation import onsets, template_flags, write_splits
from logpulse.anomaly.schemas import AnomalyRequest
from logpulse.config import load_config
from logpulse.state import LogPulseState


def run_foundation(parsed_logs: Path, structured: Path, windows_path: Path, out_dir: Path, splits: dict[str, Any],
                   cfg: dict[str, Any], window: str) -> dict[str, Any]:
    """W1: template flags, onsets, entity windows, entity anomalies. Returns the state keys."""
    t0 = time.perf_counter()
    root, anom = out_dir, out_dir / "anomaly"
    flags = template_flags(parsed_logs)
    flags.write_parquet(root / "template_flags.parquet")

    ons = onsets(parsed_logs, structured, splits, cfg)
    ons.write_parquet(root / "onsets.parquet")

    lines = line_table(parsed_logs, structured, flags, window)
    ew = entity_windows(lines, splits, cfg)
    ew.write_parquet(anom / "entity_windows.parquet")

    windows = pl.read_parquet(windows_path)
    ev = anomaly_events(lines, windows, ew, splits, cfg)
    ev.write_parquet(anom / "anomaly_events.parquet")

    flagged = windows.filter(pl.col("classification").is_in(["anomaly", "early_warning"])).height
    summary = {
        "template_flags": {c: int(flags[c].sum()) for c in flags.columns if c.startswith("is_")},
        "onsets": {f"{r['entity_type']}/{r['split']}": int(r["len"]) for r in
                   ons.group_by("entity_type", "split").len().sort("entity_type", "split").iter_rows(named=True)},
        "onsets_holdout_system": int(ons.filter((pl.col("entity_type") == "system") & pl.col("is_holdout")).height),
        "entity_windows": {r["entity_type"]: int(r["len"]) for r in ew.group_by("entity_type").len().iter_rows(named=True)},
        "flagged_system_windows": flagged,
        "flagged_windows_with_events": int(ev["window_start"].n_unique()) if ev.height else 0,
        "anomaly_events": ev.height,
        "anomaly_events_by_type": {r["entity_type"]: int(r["len"]) for r in ev.group_by("entity_type").len().iter_rows(named=True)},
        "anomaly_events_by_severity": {r["severity"]: int(r["len"]) for r in ev.group_by("severity").len().iter_rows(named=True)},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (anom / "foundation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "template_flags_path": str(root / "template_flags.parquet"),
        "onsets_path": str(root / "onsets.parquet"),
        "entity_windows_path": str(anom / "entity_windows.parquet"),
        "anomaly_events_path": str(anom / "anomaly_events.parquet"),
        "n_anomaly_events": ev.height,
        "foundation_summary": summary,
    }


def run_anomaly(state: LogPulseState, **request_overrides: Any) -> dict[str, Any]:
    parsed = state.get("parsed_path")
    if not parsed:
        raise KeyError("Anomaly agent needs 'parsed_path' from the parser agent.")
    started = datetime.now()
    cfg = load_config(state.get("config_path"))
    out_root = Path(state.get("output_dir", "logpulse_out"))
    out_dir = out_root / "anomaly"
    window = state.get("window_size", cfg.get("window", "5m"))

    print("[anomaly] converting parser output", flush=True)
    input_path = to_anomaly_input(parsed, out_dir / "parsed_logs.parquet")
    splits = write_splits(input_path, out_root / "splits.json", cfg)

    print("[anomaly] scoring windows (baselines from the train split only)", flush=True)
    request = AnomalyRequest(parsed_parquet_path=str(input_path), output_dir=str(out_dir), window_size=window,
                             baseline_until=splits["train"][1], **request_overrides)
    result = AnomalyAgent().run(request)
    print(f"[anomaly] {result.total_windows:,} windows: {result.anomaly_windows:,} anomaly, "
          f"{result.early_warning_windows:,} early_warning, {result.benign_volume_spikes:,} benign spikes "
          f"({result.elapsed_seconds:.1f}s)", flush=True)

    print("[anomaly] W1 foundation: flags, onsets, entity windows, entity anomalies", flush=True)
    found = run_foundation(input_path, Path(parsed), Path(result.windows_parquet_path), out_root, splits, cfg, window)
    print(f"[anomaly] {found['n_anomaly_events']:,} anomaly events "
          f"{found['foundation_summary']['anomaly_events_by_type']} ({found['foundation_summary']['seconds']}s)", flush=True)

    anomalies = json.loads(Path(result.anomalies_json_path).read_text(encoding="utf-8"))
    summary = result.model_dump(exclude={"top_anomalies", "multi_service_patterns", "benign_spike_examples"})
    return {
        "anomaly_input_path": str(input_path),
        "windows_parquet_path": result.windows_parquet_path,
        "anomaly_summary_path": result.summary_path,
        "anomalies": anomalies,
        "anomaly_result": summary,
        "splits_path": str(out_root / "splits.json"),
        **found,
        "trace": [{"node": "detect", "started": started.isoformat(timespec="seconds"),
                   "seconds": round((datetime.now() - started).total_seconds(), 1), "skipped": False,
                   "summary": f"{result.anomaly_windows} anomaly + {result.early_warning_windows} early_warning windows; "
                              f"{found['n_anomaly_events']} entity anomaly events"}],
    }


def anomaly_node(state: LogPulseState) -> dict[str, Any]:
    """LangGraph-compatible node."""
    return run_anomaly(state)
