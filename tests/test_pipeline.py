"""End-to-end tests on the bundled BGL_2k sample. Run: python -m pytest -q"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import polars as pl
import pytest

from logpulse.anomaly.adapter import ANOMALY_INPUT_SCHEMA, to_anomaly_input
from logpulse.parser.parse_bgl import run_pipeline as parse
from logpulse.parser.parser_agent import ParserAgent, StreamParser
from logpulse.pipeline import build_pipeline

DATA = Path(__file__).resolve().parent.parent / "data"
LOG = DATA / "BGL_2k.log"
GT = DATA / "BGL_2k.log_structured.csv"


@pytest.fixture(scope="module")
def parsed(tmp_path_factory):
    out = tmp_path_factory.mktemp("parsed")
    return parse(LOG, out, ground_truth=GT, skip_csv=True, progress=lambda *_: None)


def test_parser_reads_every_line_accurately(parsed):
    assert parsed.stats.total_lines == 2000
    assert not parsed.df["is_malformed"].any()
    assert parsed.gt_result["grouping_accuracy"] > 0.95


def test_labels_are_not_features(parsed):
    from logpulse.parser.parse_bgl import FEATURE_COLUMNS, LABEL_COLUMNS
    assert not set(FEATURE_COLUMNS) & set(LABEL_COLUMNS)


def test_adapter_schema_and_mapping(parsed, tmp_path):
    out = to_anomaly_input(parsed.paths["parquet"], tmp_path / "parsed_logs.parquet")
    df = pl.read_parquet(out)
    assert df.columns == ANOMALY_INPUT_SCHEMA.names
    assert df.height == 2000
    assert set(df["level"].unique()) <= {"INFO", "WARNING", "ERROR", "SEVERE", "FATAL", "FAILURE"}
    assert df.filter(pl.col("level") == "FATAL")["severity_rank"].unique().to_list() == [60]
    assert df["is_alert"].sum() == 143


def test_malformed_lines_survive_the_whole_pipeline(tmp_path):
    lines = LOG.read_text().splitlines()[:200] + [
        "KERNDTLB 1118553175 2005.06.11 R30-M0",                                      # truncated
        "- notanumber 2005.06.03 R02-M1-N0 2005-06-03-15.42.50.675872 R02-M1-N0 RAS KERNEL INFO x",
        "",
    ]
    log = tmp_path / "bad.log"
    log.write_text("\n".join(lines) + "\n")
    result = build_pipeline().invoke({"log_path": str(log), "output_dir": str(tmp_path / "out")})
    assert result["parse_summary"]["lines_malformed"] == 2
    windows = pd.read_parquet(result["windows_parquet_path"])
    assert len(windows) > 0


def test_end_to_end_pipeline(tmp_path):
    def parser_fn(state):
        return ParserAgent(ground_truth=str(GT)).run(state)

    result = build_pipeline(parser_fn=parser_fn).invoke(
        {"log_path": str(LOG), "output_dir": str(tmp_path / "out"), "window_size": "5m"})
    ar = result["anomaly_result"]
    assert ar["total_windows"] > 0
    assert ar["anomaly_windows"] + ar["early_warning_windows"] > 0
    assert ar["validation_metrics"]["ground_truth_available"]
    assert result["anomalies"] and "sample_logs" in result["anomalies"][0]


def test_stream_parser_matches_batch(parsed):
    sp = StreamParser(parsed.paths["drain3"])
    with LOG.open() as fh:
        rows = [sp.parse_line(line, i) for i, line in enumerate(fh, start=1)]
    batch_ids = parsed.df["event_id"].astype(str).tolist()
    assert [r["event_id"] for r in rows] == batch_ids


def _scenario(tmp_path):
    """Hand-made clues with a known correct grouping."""
    import datetime as dt
    t = lambda m: dt.datetime(2005, 6, 1) + dt.timedelta(minutes=m)
    rows = [  # minute, node, service, severity, event
        (1, "R01-M0-N1-C:J02-U01", "KERNEL", 60, "E1"),    # kernel fault
        (3, "R01-M0-N1-C:J02-U01", "APP", 60, "E2"),       # app crash on same node -> kernel_then_app
        (2, "R05-M1-N3-C:J05-U01", "KERNEL", 50, "E3"),    # other rack, other event -> separate
        (6, "R09-M0-N0-C:J02-U01", "KERNEL", 60, "E1"),    # same event spreads -> joins first incident
        (2, "UNKNOWN", "MMCS", 40, "E5"),                  # system service, nothing shared -> separate
        (180, "R01-M0-N1-C:J02-U01", "KERNEL", 60, "E4"),  # 3 hours later -> new incident
    ]
    logs = pl.DataFrame({
        "line_id": list(range(1, len(rows) + 1)), "timestamp": [t(r[0]) for r in rows],
        "resource": [r[1] for r in rows], "rack": [None if r[1] == "UNKNOWN" else r[1][:3] for r in rows],
        "service": [r[2] for r in rows], "severity_rank": [r[3] for r in rows], "event_id": [r[4] for r in rows],
        "event_template": [f"tpl {r[4]}" for r in rows], "message": [f"msg {r[4]}" for r in rows],
        "is_alert": [False] * len(rows), "label": ["-"] * len(rows),
    }).with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    ws = [t(m) for m in range(0, 200, 5)]
    win = pl.DataFrame({"window_start": ws, "window_end": [w + dt.timedelta(minutes=5) for w in ws],
                        "classification": ["anomaly"] * len(ws), "anomaly_score": [5.0] * len(ws)}
                       ).with_columns(pl.col("window_start", "window_end").cast(pl.Datetime("us")))
    logs.write_parquet(tmp_path / "logs.parquet")
    win.write_parquet(tmp_path / "win.parquet")
    return tmp_path / "logs.parquet", tmp_path / "win.parquet"


def test_correlation_linking_rules(tmp_path):
    import json
    from logpulse.correlation.correlation_agent import CorrelationAgent
    logs, win = _scenario(tmp_path)
    result = CorrelationAgent().run(logs, win, tmp_path / "out")
    incidents = json.loads(Path(result["incidents_path"]).read_text())
    groups = sorted(tuple(sorted(e["event_id"] for e in i["timeline"])) for i in incidents)
    assert groups == [("E1", "E1", "E2"), ("E3",), ("E4",), ("E5",)]
    first = next(i for i in incidents if len(i["timeline"]) == 3)
    assert first["links"] == {"kernel_then_app": 1, "same_event": 1}
    assert first["scope"] == "multi_rack"
    assert first["root_cause"]["line_id"] == 1
    assert next(i for i in incidents if i["root_cause"]["event_id"] == "E5")["scope"] == "system_service"


def test_correlation_root_cause_points_at_raw_line(tmp_path):
    result = build_pipeline().invoke({"log_path": str(LOG), "output_dir": str(tmp_path / "out")})
    assert result["correlation_summary"]["incidents"] > 0
    raw = LOG.read_text().splitlines()
    for inc in result["incidents"][:10]:
        rc = inc["root_cause"]
        assert rc["message"][:30] in raw[rc["line_id"] - 1]


def test_correlation_confidence_kind_and_explanation(tmp_path):
    import json
    from logpulse.correlation.correlation_agent import CorrelationAgent
    logs, win = _scenario(tmp_path)
    incidents = json.loads(Path(CorrelationAgent().run(logs, win, tmp_path / "out")["incidents_path"]).read_text())
    first = next(i for i in incidents if len(i["timeline"]) == 3)
    assert first["kind"] == "anomaly"
    assert first["fatal_events"] == 3
    assert first["root_cause"]["confidence"] == "high"            # R01 five minutes before R09
    assert first["root_cause"]["racks_tied_for_first"] == ["R01"]
    assert first["explanation"].startswith("Started on R01-M0 (KERNEL FATAL, line 1")
    system = next(i for i in incidents if i["scope"] == "system_service")
    assert system["root_cause"]["confidence"] == "low"


def test_rack_tie_levels():
    import numpy as np
    from logpulse.correlation.correlation_agent import CorrelationAgent
    agent = CorrelationAgent()
    racks = ["R01", "R02", "R03", "R04", "R05"]
    level = lambda times: agent.rack_confidence(list(range(len(times))), racks[: len(times)], np.array(times))[0]
    assert level([0, 300]) == "high"
    assert level([0, 10, 20]) == "medium"
    assert level([0, 5, 10, 15, 20]) == "low"


def test_show_viewer_runs(tmp_path, capsys):
    import sys
    from logpulse.correlation import show
    out = tmp_path / "out"
    build_pipeline(parser_fn=lambda s: ParserAgent().run(s)).invoke({"log_path": str(LOG), "output_dir": str(out)})
    sys.argv = ["show", "--out", str(out), "--top", "3"]
    show.main()
    sys.argv = ["show", "--out", str(out), "--incident", "INC-00001"]
    show.main()
    text = capsys.readouterr().out
    assert "CORRELATION SUMMARY" in text and "ROOT CAUSE" in text and "raw line" in text
