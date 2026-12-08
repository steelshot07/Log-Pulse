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
