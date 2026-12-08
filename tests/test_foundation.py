"""W1 foundation tests: splits, onsets, template flags, entity anomalies, no look-ahead. Run: python -m pytest -q"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from logpulse.anomaly.anomaly_agent import AnomalyAgent
from logpulse.anomaly.foundation import load_splits, make_splits, onsets, split_of, template_flags
from logpulse.anomaly.schemas import AnomalyRequest
from logpulse.config import load_config
from logpulse.pipeline import build_pipeline

DATA = Path(__file__).resolve().parent.parent / "data"
LABEL_COLS = {"label", "is_alert", "ground_truth_alerts", "ground_truth_label", "is_anomaly"}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("w1")
    return build_pipeline().invoke({"log_path": str(DATA / "BGL_2k.log"), "output_dir": str(out)})


def test_splits_are_ordered_with_purge_gaps():
    cfg = load_config()
    t0, t1 = datetime(2005, 6, 1), datetime(2006, 1, 1)
    s = make_splits(t0, t1, cfg)
    tr, va, te, ho = (tuple(map(datetime.fromisoformat, s[k])) for k in ("train", "val", "test", "holdout"))
    purge = timedelta(minutes=cfg["splits"]["purge_minutes"])
    assert tr[0] == t0 and te[1] == t1
    assert va[0] - tr[1] == purge and te[0] - va[1] == purge
    assert te[0] <= ho[0] < ho[1] == te[1]
    assert split_of(tr[1] + purge / 2, s) == "purge" and split_of(va[0], s) == "val"


def test_two_bursts_give_two_onsets(tmp_path):
    t = datetime(2005, 7, 1, 10, 0)
    times = [t, t + timedelta(minutes=10), t + timedelta(minutes=20),          # burst 1
             t + timedelta(hours=2, minutes=30), t + timedelta(hours=2, minutes=35)]  # burst 2 (gap > 60 min)
    pl.DataFrame({"line_id": list(range(1, 6)), "timestamp": times, "rack": ["R01"] * 5,
                  "label": ["KERNDTLB"] * 5, "is_alert": [True] * 5}).write_parquet(tmp_path / "p.parquet")
    pl.DataFrame({"line_num": list(range(1, 6)), "midplane": ["R01-M0"] * 5}).write_parquet(tmp_path / "s.parquet")
    splits = make_splits(t - timedelta(days=10), t + timedelta(days=1), load_config())
    o = onsets(tmp_path / "p.parquet", tmp_path / "s.parquet", splits, load_config())
    sys = o.filter(pl.col("entity_type") == "system").sort("ts")
    assert sys.height == 2
    assert sys["ts"].to_list() == [times[0], times[3]] and sys["end_ts"].to_list() == [times[2], times[4]]
    assert sys["n_lines"].to_list() == [3, 2] and set(o["entity_type"]) == {"system", "rack", "midplane"}


def test_template_flags(tmp_path):
    pl.DataFrame({"event_id": ["E1", "E2", "E3"],
                  "event_template": ["<NUM> ddr error(s) detected and corrected", "Ido packet timeout",
                                     "mmcs_db_server has been started --reconnect-retries"]}).write_parquet(tmp_path / "t.parquet")
    f = {r["event_id"]: r for r in template_flags(tmp_path / "t.parquet").iter_rows(named=True)}
    assert f["E1"]["is_corrected"] and f["E2"]["is_timeout_retry"]
    assert f["E3"]["is_restart"] and not f["E3"]["is_timeout_retry"]   # startup banner is a restart, not a timeout


def test_every_flagged_window_has_an_event_with_real_evidence(run):
    w = pl.read_parquet(run["windows_parquet_path"]).filter(pl.col("classification").is_in(["anomaly", "early_warning"]))
    ev = pl.read_parquet(run["anomaly_events_path"])
    assert w.height > 0 and run["n_anomaly_events"] == ev.height
    assert set(w["window_start"]) <= set(ev["window_start"])
    ids = set(pl.read_parquet(run["anomaly_input_path"], columns=["line_id"])["line_id"])
    used = set(ev["evidence_line_ids"].explode().drop_nulls())
    assert used and used <= ids
    assert ev["anomaly_id"].is_unique().all()


def test_no_label_columns_in_w1_feature_outputs(run):
    for key in ("entity_windows_path", "anomaly_events_path"):
        assert not LABEL_COLS & set(pl.read_parquet(run[key]).columns), key


def test_entity_errors_add_up_to_the_system_window(run):
    lines = pl.read_parquet(run["anomaly_input_path"], columns=["line_id", "timestamp", "severity_rank"])
    mids = pl.read_parquet(run["parsed_path"], columns=["line_num", "midplane"]).select(
        pl.col("line_num").cast(pl.Int64).alias("line_id"), pl.col("midplane").cast(pl.String))
    no_loc = (lines.join(mids, on="line_id").filter(pl.col("midplane").is_null() & (pl.col("severity_rank") >= 40))
                   .group_by(pl.col("timestamp").dt.truncate("5m").alias("window_start")).len())
    ew = (pl.read_parquet(run["entity_windows_path"]).filter(pl.col("entity_type") == "midplane")
            .group_by("window_start").agg(pl.col("error_events").sum()))
    w = pl.read_parquet(run["windows_parquet_path"]).select("window_start", "error_events")
    chk = (w.join(ew, on="window_start", how="left", suffix="_mid").join(no_loc, on="window_start", how="left")
            .with_columns(pl.col("error_events_mid").fill_null(0) + pl.col("len").fill_null(0)))
    assert (chk["error_events"] == chk["error_events_mid"]).all()


def test_scores_do_not_look_ahead(run, tmp_path):
    """Scores of train-period windows must not change when the future is removed from the input."""
    splits = load_splits(run["splits_path"])
    cut = datetime.fromisoformat(splits["val"][1])
    full = pl.read_parquet(run["anomaly_input_path"])
    full.filter(pl.col("timestamp") < cut).write_parquet(tmp_path / "past.parquet")
    a = AnomalyAgent().run(AnomalyRequest(parsed_parquet_path=run["anomaly_input_path"], output_dir=str(tmp_path / "a"),
                                          baseline_until=splits["train"][1]))
    b = AnomalyAgent().run(AnomalyRequest(parsed_parquet_path=str(tmp_path / "past.parquet"), output_dir=str(tmp_path / "b"),
                                          baseline_until=splits["train"][1]))
    wa = pl.read_parquet(a.windows_parquet_path).filter(pl.col("window_start") < cut).sort("window_start")
    wb = pl.read_parquet(b.windows_parquet_path).sort("window_start")
    assert wa.height == wb.height > 0
    assert np.allclose(wa["anomaly_score"].to_numpy(), wb["anomaly_score"].to_numpy())
    assert (wa["classification"] == wb["classification"]).all()
