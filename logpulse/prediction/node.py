"""node.py - wraps the PredictionAgent as a LogPulse pipeline node (runs after the correlation agent)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from logpulse import llm
from logpulse.anomaly.foundation import load_splits
from logpulse.config import load_config, window_minutes
from logpulse.prediction.prediction_agent import PredictionAgent
from logpulse.state import LogPulseState


def run_prediction(state: LogPulseState) -> dict[str, Any]:
    for k in ("incidents_path", "incident_lines_path", "windows_parquet_path", "anomaly_input_path", "splits_path"):
        if not state.get(k):
            raise KeyError(f"Prediction agent needs '{k}' (from the anomaly and correlation agents).")
    started = datetime.now()
    cfg = load_config(state.get("config_path"))
    out_dir = Path(state.get("output_dir", "logpulse_out")) / "prediction"
    r = PredictionAgent().run(state["incidents_path"], state["windows_parquet_path"], state["anomaly_input_path"],
                              load_splits(state["splits_path"]), out_dir, cfg, window_minutes(cfg),
                              flags_path=state.get("template_flags_path"), incident_lines_path=state["incident_lines_path"])
    m = r["metrics"]
    test = m["evaluation"].get("test", {})
    high = test.get("tiers", {}).get("High", {})
    print(f"[prediction] {m['chosen_model']['family']}: tiers {m['tier_counts']}; test AUC {test.get('auc')}, "
          f"High precision {high.get('precision')}, {high.get('false_alarms_per_day')} false alarms/day; "
          f"notes {m['notes']} ({m['elapsed_seconds']}s)", flush=True)
    top = sorted((x for x in r["records"] if x["risk_tier"] == "High"), key=lambda x: -x["risk_score"])[:50]
    return {
        "risk_forecast_path": r["risk_forecast_path"],
        "prediction_metrics_path": r["prediction_metrics_path"],
        "system_risk_path": r["system_risk_path"],
        "system_risk": {k: m.get("system_risk", {}).get(k) for k in ("available", "latest", "evaluation", "honesty")},
        "risk_forecast": top,
        "prediction_result": {k: m.get(k) for k in ("question", "target", "chosen_model", "tiers", "tier_counts", "notes",
                                                    "risk_patterns")}
                             | {"test": test, "holdout": m["evaluation"].get("holdout"), "llm_calls": dict(llm.CALLS)},
        "trace": [{"node": "prediction", "started": started.isoformat(timespec="seconds"),
                   "seconds": round((datetime.now() - started).total_seconds(), 1), "skipped": False,
                   "summary": f"{m['tier_counts']} via {m['chosen_model']['family']}"}],
    }


def prediction_node(state: LogPulseState) -> dict[str, Any]:
    return run_prediction(state)
