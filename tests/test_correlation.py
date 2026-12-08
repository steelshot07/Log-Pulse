"""Correlation agent tests on small synthetic logs. Run: python -m pytest -q"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import polars as pl

from logpulse.correlation.correlation_agent import CorrelationAgent, CorrelationConfig

_ID = iter(range(1, 10_000_000))


def _log(ts, mid, comp, eid, sev=60, node="N1"):
    rack = mid.split("-")[0] if mid else None
    return dict(line_id=next(_ID), timestamp=ts, epoch=0.0, resource=f"{mid}-{node}-C:J02-U01" if mid else "UNKNOWN",
                rack=rack, subsystem="X", service=comp, level="FATAL" if sev >= 60 else "INFO", severity_rank=sev,
                label="-", is_alert=False, event_id=eid, event_template=f"template {eid}", parameters=[],
                message=f"msg {eid}", parse_ok=True)


def _window(start, cls="anomaly"):
    return dict(window_start=start, window_end=start + timedelta(minutes=5), total_events=10, error_events=5,
                fatal_events=5, warning_events=0, unique_services=1, unique_resources=1, unique_templates=1,
                ground_truth_alerts=0, rarity_critical_score=1.0, error_rate=0.5, error_z=5.0, rate_z=5.0,
                rarity_z=5.0, volume_z=0.0, anomaly_score=9.0, classification=cls)


def _run(tmp_path, logs, wins, **cfg):
    tmp_path.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(logs).write_parquet(tmp_path / "logs.parquet")
    pl.DataFrame(wins).write_parquet(tmp_path / "win.parquet")
    r = CorrelationAgent(CorrelationConfig(**cfg)).run(tmp_path / "logs.parquet", tmp_path / "win.parquet", tmp_path / "out")
    return r, json.loads(open(r["incidents_path"], encoding="utf-8").read())


def test_cascade_is_one_incident_and_the_first_rack_is_blamed(tmp_path):
    t0, t1 = datetime(2005, 7, 1, 10, 0), datetime(2005, 7, 1, 20, 0)     # second, unrelated incident 10 h later
    logs = [_log(t0, "R05-M0", "KERNEL", "E1"), _log(t0 + timedelta(minutes=2), "R05-M0", "APP", "E2"),   # kernel -> app
            _log(t0 + timedelta(minutes=7), "R06-M1", "APP", "E2"),                                     # same event spreads
            _log(t1, "R09-M0", "MMCS", "E3"),
            _log(t0 - timedelta(hours=1), "R01-M0", "KERNEL", "E9", sev=20)]                            # INFO: ignored
    wins = [_window(t0), _window(t0 + timedelta(minutes=5), "early_warning"), _window(t1)]
    r, inc = _run(tmp_path, logs, wins)
    assert [i["incident_id"] for i in inc] == ["INC-00001", "INC-00002"]
    rc = inc[0]["root_cause"]
    assert rc["rack"] == "R05" and rc["event_id"] == "E1" and rc["line_id"] == logs[0]["line_id"]
    assert rc["confidence"] == "high" and inc[0]["scope"] == "multi_rack"
    assert {"kernel_then_app", "same_event"} <= set(inc[0]["links"])
    assert inc[1]["root_cause"]["rack"] == "R09"
    lines = pl.read_parquet(r["incident_lines_path"])                                                 # every ERROR+ line mapped
    assert sorted(lines["line_id"]) == sorted(x["line_id"] for x in logs[:4])


def test_simultaneous_start_is_a_tie(tmp_path):
    t0 = datetime(2005, 7, 1, 10, 0)
    r, inc = _run(tmp_path, [_log(t0, f"R0{i}-M0", "KERNEL", "E1") for i in range(5)], [_window(t0)])
    rc = inc[0]["root_cause"]
    assert rc["confidence"] == "low" and len(rc["racks_tied_for_first"]) == 5


def test_rarity_uses_only_the_past(tmp_path):
    """E1 is common AFTER the cutoff only: rare for a train-only baseline, common if the future is used."""
    t0 = datetime(2005, 7, 1, 0, 0)
    cut = t0 + timedelta(hours=10)
    logs = [_log(t0 + timedelta(hours=1), "R01-M0", "KERNEL", "E0")]                       # one past window
    logs += [_log(cut + timedelta(minutes=5 * k), "R02-M0", "KERNEL", "E1") for k in range(40)]
    wins = [_window(t0 + timedelta(minutes=5 * k), "normal") for k in range(120)]         # 10 h of normal windows
    wins += [_window(cut + timedelta(minutes=5 * k)) for k in range(40)]
    _, future = _run(tmp_path / "a", logs, wins)
    _, past = _run(tmp_path / "b", logs, wins, baseline_until=cut.isoformat())
    share = lambda inc: next(i for i in inc if i["root_cause"]["event_id"] == "E1")["root_cause"]["evidence"]["event_type_window_share"]  # noqa: E731
    assert share(future) > 0.05 and share(past) == 0.0


def test_storm_window_becomes_one_incident(tmp_path):
    t0 = datetime(2005, 7, 1, 10, 0)
    logs = [_log(t0 + timedelta(seconds=k), f"R{k:02d}-M0", "KERNEL", f"E{k}") for k in range(12)]   # 12 racks, 12 events
    _, split = _run(tmp_path / "a", logs, [_window(t0)], storm_min_midplanes=0)
    _, storm = _run(tmp_path / "b", logs, [_window(t0)], storm_min_midplanes=10)
    assert len(split) == 12 and len(storm) == 1 and storm[0]["scope"] == "system_wide"
    assert storm[0]["links"].get("same_storm_window") == 11
