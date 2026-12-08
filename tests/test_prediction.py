"""Prediction agent tests: no label leakage, no look-ahead, tier cut-offs chosen without test labels. Run: python -m pytest -q"""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from logpulse import llm
from logpulse.anomaly.foundation import load_splits
from logpulse.config import load_config
from logpulse.pipeline import build_pipeline
from logpulse.prediction.features import EARLY_FEATURES, FULL_FEATURES, LABEL_COLS, early_features, incident_table
from logpulse.prediction.prediction_agent import PredictionAgent, precision_cutoff

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "out_full"


def test_llm_is_off_in_tests():
    assert not llm.available()


def test_no_label_is_a_feature():
    assert not LABEL_COLS & (set(EARLY_FEATURES) | set(FULL_FEATURES))


def _incident(start, timeline=(), service="KERNEL", template="ciod: failed to read message prefix", rc_after=None):
    """Minimal incident in the correlation agent's schema."""
    rc_time = start + (rc_after or timedelta(0))
    first = {"time": str(start), "place": "R01-M0", "node": "R01-M0-N1", "service": service, "event_id": "E1",
             "template": template, "lines": 3, "first_line_id": 1}
    return {"incident_id": "INC-00001", "start_time": str(start), "end_time": str(start + timedelta(minutes=30)),
            "duration_minutes": 30.0, "kind": "anomaly", "scope": "rack", "error_lines": 10, "fatal_events": 10, "clues": 3,
            "flagged_windows": 2, "peak_anomaly_score": 9.0, "nodes_count": 2, "midplanes_count": 2, "racks": ["R01"],
            "midplanes": ["R01-M0"], "services": [service],
            "root_cause": {"line_id": 99 if rc_after else 1, "time": str(rc_time), "node": "R01-M0-N1", "midplane": "R01-M0",
                           "rack": "R01", "service": service, "level": "FATAL", "event_id": "E9" if rc_after else "E1",
                           "template": template, "message": template, "confidence": "high"},
            "timeline": [first, *timeline]}


def test_early_features_use_only_the_incidents_own_first_5_minutes(tmp_path):
    t0 = datetime(2005, 7, 1, 10, 0)
    def line(lid, ts, mid, eid, iid="INC-00001", alert=False):
        return dict(line_id=lid, incident_id=iid, timestamp=ts, rack=mid[:3], resource=f"{mid}-N1", service="KERNEL",
                    event_id=eid, severity_rank=60, is_alert=alert, midplane=mid)
    lines = pl.DataFrame([line(1, t0 + timedelta(minutes=1), "R01-M0", "E1", alert=True),
                          line(2, t0 + timedelta(minutes=3), "R02-M0", "E2"),
                          line(3, t0 + timedelta(minutes=6), "R03-M0", "E3", alert=True),     # after minute 5
                          line(4, t0 + timedelta(minutes=2), "R04-M0", "E4", iid="INC-00002")])  # other incident
    pl.DataFrame([dict(window_start=t0, anomaly_score=9.0, classification="anomaly", error_rate=0.2, error_z=3.0,
                       rate_z=3.0, rarity_z=1.0, volume_z=0.0)]).write_parquet(tmp_path / "w.parquet")
    inc = incident_table([_incident(t0), _incident(t0 + timedelta(minutes=2)) | {"incident_id": "INC-00002"}])
    f = {r["incident_id"]: r for r in early_features(inc, lines, tmp_path / "w.parquet", tmp_path / "unused.parquet").iter_rows(named=True)}
    a = f["INC-00001"]
    assert a["e_lines"] == 2 and a["e_racks"] == 2 and a["e_templates"] == 2 and a["e_fatal"] == 2 and a["w_score"] == 9.0
    assert a["labelled_alerts"] == 2 and a["first_window_alerts"] == 1        # labels: evaluation columns only
    assert f["INC-00002"]["e_lines"] == 1 and f["INC-00002"]["h_incidents_24h"] == 1


def test_risk_patterns_follow_the_rules():
    from logpulse.prediction.patterns import risk_patterns
    pc = load_config()["prediction"]["patterns"]
    t0 = datetime(2005, 7, 1, 10, 0)
    base = dict(p_corrected=0, p_timeout_retry=0, p_restart=0, e_fatal=0, w_error_z=0)
    late = [{"time": str(t0 + timedelta(minutes=20)), "place": "R01-M0", "node": "x", "service": "KERNEL", "event_id": "E7",
             "template": "machine check interrupt parity error", "lines": 1, "first_line_id": 7}]       # after minute 5
    inc = _incident(t0, late)
    assert risk_patterns(base, inc, pc)[0]["pattern"] == "mixed / low signal"          # late hardware text is ignored
    assert risk_patterns(base | {"p_timeout_retry": 5}, inc, pc)[0]["pattern"] == "increasing latency (proxy)"
    assert risk_patterns(base | {"p_corrected": 5}, inc, pc)[0]["pattern"] == "resource saturation (proxy)"
    assert risk_patterns(base | {"e_fatal": 50}, inc, pc)[0]["pattern"] == "error spike"
    hw = _incident(t0, service="HARDWARE", template="NodeCard power module <*> is not accessible")
    assert risk_patterns(base | {"e_fatal": 50}, hw, pc)[0]["pattern"] == "hardware fault"


def test_evidence_and_root_cause_only_from_the_first_5_minutes():
    from logpulse.prediction.patterns import early_root, evidence_ids
    t0 = datetime(2005, 7, 1, 10, 0)
    tl = [{"time": str(t0 + timedelta(minutes=2)), "first_line_id": 2},
          {"time": str(t0 + timedelta(minutes=8)), "first_line_id": 3}]                    # after minute 5
    inc = _incident(t0, tl, rc_after=timedelta(minutes=9))                                # root cause found later
    assert evidence_ids(inc, 5, 5) == [1, 2]
    assert early_root(inc, 5)["visible_at_rating"] is False and early_root(inc, 5)["line_id"] == 1


def test_system_risk_signals_use_only_the_past():
    from logpulse.prediction.system_risk import hourly_signals
    t0 = datetime(2005, 7, 1, 0, 0)
    starts = [t0 + timedelta(hours=2, minutes=58), t0 + timedelta(hours=5)]
    h = hourly_signals(starts, ["High", "Low"], t0, t0 + timedelta(hours=6), 5, 60)
    at = {r["time"]: r for r in h.iter_rows(named=True)}
    assert at[t0 + timedelta(hours=3)]["recent_24h"] == 0          # started 2 min earlier, not yet rated at 03:00
    assert at[t0 + timedelta(hours=4)]["recent_24h"] == 1 and at[t0 + timedelta(hours=4)]["recent_high_24h"] == 1
    assert at[t0 + timedelta(hours=2)]["incident_next"] == 1        # 02:58 is within the next hour of 02:00
    assert at[t0 + timedelta(hours=3)]["incident_next"] == 0


def test_precision_cutoff_meets_the_target():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    s = y * 0.5 + rng.random(400)
    cut, how = precision_cutoff(s, y, 0.8, 5)
    flagged = s >= cut
    assert how.startswith("precision") and y[flagged].mean() >= 0.8 and flagged.sum() >= 5


def test_pipeline_runs_end_to_end_on_the_sample(tmp_path):
    r = build_pipeline().invoke({"log_path": str(ROOT / "data" / "BGL_2k.log"), "output_dir": str(tmp_path)})
    recs = json.loads(Path(r["risk_forecast_path"]).read_text(encoding="utf-8"))
    incs = json.loads(Path(r["incidents_path"]).read_text(encoding="utf-8"))
    assert [x["incident_id"] for x in recs] == [i["incident_id"] for i in incs]
    assert all(x["risk_tier"] in ("High", "Medium", "Low") for x in recs)
    assert all(x["risk_pattern"] and x["risk_patterns"] for x in recs)
    ids = set(pl.read_parquet(r["anomaly_input_path"], columns=["line_id"])["line_id"])
    assert all(e["line_id"] in ids for x in recs for e in x["evidence"])
    assert Path(r["system_risk_path"]).exists()
    assert [t["node"] for t in r["trace"]][-1] == "prediction"


@pytest.mark.skipif(not (FULL / "correlation" / "incident_lines.parquet").exists(), reason="needs the full-data run in out_full/")
def test_tiers_do_not_depend_on_test_labels_and_incidents_are_untouched(tmp_path):
    """Removing every TEST-period label must not change any score or cut-off; incidents.json must not change."""
    cfg = copy.deepcopy(load_config())
    cfg["prediction"].update(tuning="quick", llm_notes=0)
    splits = load_splits(FULL / "splits.json")
    src = FULL / "correlation" / "incidents.json"
    before = hashlib.sha256(src.read_bytes()).hexdigest()
    win, parsed, lines = FULL / "anomaly" / "anomaly_windows.parquet", FULL / "anomaly" / "parsed_logs.parquet", \
        FULL / "correlation" / "incident_lines.parquet"

    a = PredictionAgent().run(src, win, parsed, splits, tmp_path / "a", cfg, incident_lines_path=lines)
    test_start = datetime.fromisoformat(splits["test"][0])
    (pl.scan_parquet(parsed).with_columns(pl.when(pl.col("timestamp") >= test_start).then(False)
                                            .otherwise(pl.col("is_alert")).alias("is_alert"))
       .sink_parquet(tmp_path / "no_test_labels.parquet"))
    b = PredictionAgent().run(src, win, tmp_path / "no_test_labels.parquet", splits, tmp_path / "b", cfg,
                              incident_lines_path=lines)

    assert hashlib.sha256(src.read_bytes()).hexdigest() == before
    assert a["metrics"]["tiers"] == b["metrics"]["tiers"]
    assert [r["risk_score"] for r in a["records"]] == [r["risk_score"] for r in b["records"]]
    assert [r["risk_tier"] for r in a["records"]] == [r["risk_tier"] for r in b["records"]]
    assert {r["risk_tier"] for r in a["records"]} == {"High", "Medium", "Low"}
    assert b["metrics"]["evaluation"]["test"]["severe"] == 0          # the labels really were removed
