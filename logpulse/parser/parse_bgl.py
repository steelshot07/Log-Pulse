#!/usr/bin/env python3
"""
parse_bgl.py - LogPulse ingestion & parsing layer for the BGL (Blue Gene/L) dataset.

Turns raw BGL log lines into a structured, typed, queryable dataset:

    raw BGL.log
      -> header parsing + validation (malformed lines quarantined, never crash)
      -> hardware-location columns (rack / midplane / nodecard)
      -> Drain3 log templating (event_id, event_template, extracted_params)
      -> burst grouping (repeated events on one node collapsed into one burst_id)
      -> parquet + csv + templates table + schema + Drain3 state snapshot
      -> validation report (+ optional parser accuracy vs Loghub ground truth)

Label columns (ground_truth_label, is_anomaly) are kept separate and listed in
bgl_schema.json as EVALUATION-ONLY. Use `split_features_and_labels()` downstream
so detectors never see them as input features.

Usage:
    # train Drain3 on the dev sample and check parser accuracy
    python -m logpulse.parser.parse_bgl --input BGL_2k.log --output-dir out_2k \
        --ground-truth BGL_2k.log_structured.csv

    # full dataset (skip the very large CSV export)
    python -m logpulse.parser.parse_bgl --input BGL.log --output-dir out_full --skip-csv

    # inference-only on new logs with a previously trained Drain3 state
    python -m logpulse.parser.parse_bgl --input new.log --output-dir out_new --mode infer \
        --state-file out_full/drain3_state.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import pandas as pd
from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #

HEADER_FIELDS = [
    "ground_truth_label",  # Label         (EVALUATION ONLY)
    "unix_ts",             # UnixTimestamp
    "date",                # Date
    "node",                # Node
    "time_raw",            # Time
    "node_repeat",         # NodeRepeat
    "type",                # Type
    "component",           # Component
    "level",               # Level
]
N_HEADER = len(HEADER_FIELDS)

KNOWN_LEVELS = {"INFO", "WARNING", "SEVERE", "ERROR", "FATAL", "FAILURE"}
TIME_FORMAT = "%Y-%m-%d-%H.%M.%S.%f"

# Columns a detector is allowed to use as input.
FEATURE_COLUMNS = [
    "line_num", "timestamp", "unix_ts", "node", "rack", "midplane", "nodecard",
    "type", "component", "level", "raw_message",
    "event_id", "event_template", "extracted_params", "burst_id",
]
# Columns that must ONLY be used for evaluation - never as model input.
LABEL_COLUMNS = ["ground_truth_label", "is_anomaly"]
# Data-quality columns.
QUALITY_COLUMNS = ["is_malformed", "malformed_reason"]

OUTPUT_COLUMNS = FEATURE_COLUMNS + QUALITY_COLUMNS + LABEL_COLUMNS

CATEGORY_COLUMNS = [
    "type", "component", "level", "node", "rack", "midplane", "nodecard",
    "event_id", "ground_truth_label",
]

# Hardware location: R<rack>-M<midplane>-<card>... e.g. R30-M0-N9-C:J16-U01
LOCATION_RE = re.compile(r"^(?P<rack>R\d+)(?:-(?P<mid>M\d+))?(?:-(?P<card>[A-Z]\w*))?")


def split_features_and_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Downstream helper: returns (features, labels). Use this instead of df directly."""
    clean = df[~df["is_malformed"]]
    return clean[FEATURE_COLUMNS].copy(), clean[LABEL_COLUMNS].copy()


# --------------------------------------------------------------------------- #
# 1. Preprocessing + header parsing
# --------------------------------------------------------------------------- #

@dataclass
class ParseStats:
    total_lines: int = 0
    blank_lines: int = 0
    malformed_reasons: dict[str, int] = field(default_factory=dict)


def iter_raw_lines(path: Path) -> Iterator[tuple[int, str]]:
    """Yield (1-indexed line_num, line). Undecodable bytes are replaced, not fatal."""
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for i, line in enumerate(fh, start=1):
            yield i, line.rstrip("\r\n")


def parse_header(line: str) -> tuple[list[str] | None, str, str | None]:
    """
    Split one line into the 9 header fields + message.
    Returns (header_fields, message, malformed_reason). header_fields is None if malformed.
    Splits on runs of whitespace (robust to double spaces) but keeps the message intact.
    """
    parts = line.split(maxsplit=N_HEADER)
    if len(parts) < N_HEADER:
        return None, line, "too_few_fields"
    header = parts[:N_HEADER]
    message = parts[N_HEADER].strip() if len(parts) > N_HEADER else ""
    if header[8] not in KNOWN_LEVELS:
        return None, line, "unknown_level"
    return header, message, None


def read_and_parse(path: Path, stats: ParseStats, progress_every: int = 500_000) -> pd.DataFrame:
    """Read the raw file, parse headers, and return a DataFrame of string columns."""
    rows: dict[str, list] = {k: [] for k in ["line_num", *HEADER_FIELDS, "raw_message", "malformed_reason"]}

    for line_num, line in iter_raw_lines(path):
        stats.total_lines += 1
        if not line.strip():
            stats.blank_lines += 1
            continue
        header, message, reason = parse_header(line)
        rows["line_num"].append(line_num)
        rows["raw_message"].append(message)
        rows["malformed_reason"].append(reason)
        values = header if header is not None else [None] * N_HEADER
        for name, value in zip(HEADER_FIELDS, values):
            rows[name].append(value)
        if progress_every and line_num % progress_every == 0:
            print(f"  read {line_num:,} lines...", flush=True)

    df = pd.DataFrame(rows)

    # Vectorised type validation: bad timestamps -> malformed.
    df["unix_ts"] = pd.to_numeric(df["unix_ts"], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["time_raw"], format=TIME_FORMAT, errors="coerce")

    ok = df["malformed_reason"].isna()
    df.loc[ok & df["unix_ts"].isna(), "malformed_reason"] = "bad_unix_timestamp"
    ok = df["malformed_reason"].isna()
    df.loc[ok & df["timestamp"].isna(), "malformed_reason"] = "bad_time"

    df["is_malformed"] = df["malformed_reason"].notna()
    # Clear header fields of malformed rows so partial garbage never leaks downstream.
    bad = df["is_malformed"]
    df.loc[bad, HEADER_FIELDS] = None
    df.loc[bad, ["unix_ts", "timestamp"]] = pd.NA

    # Quarantined rows keep the FULL original line (re-read only those line numbers; they are rare).
    if bad.any():
        wanted = set(df.loc[bad, "line_num"])
        originals = {n: l for n, l in iter_raw_lines(path) if n in wanted}
        df.loc[bad, "raw_message"] = df.loc[bad, "line_num"].map(originals)

    for reason, n in df.loc[bad, "malformed_reason"].value_counts().items():
        stats.malformed_reasons[str(reason)] = int(n)
    return df


def add_location_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Derive rack / midplane / nodecard from the node location string."""
    loc = df["node"].astype("string").str.extract(LOCATION_RE)
    df["rack"] = loc["rack"]
    df["midplane"] = (loc["rack"] + "-" + loc["mid"]).where(loc["mid"].notna())
    df["nodecard"] = (df["midplane"] + "-" + loc["card"]).where(loc["card"].notna())
    return df


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Ground truth: '-' means normal, any other tag is an alert. EVALUATION ONLY."""
    df["is_anomaly"] = (df["ground_truth_label"].notna() & (df["ground_truth_label"] != "-")).astype(bool)
    return df


# --------------------------------------------------------------------------- #
# 2. Drain3 templating
# --------------------------------------------------------------------------- #

# BGL register-dump lines: "<field name>.......<value>", e.g.
#   "program interrupt: illegal instruction......0", "data address space................1"
# Drain would merge different field names (they differ by one word), so the field name is
# joined into ONE token before templating: "program_interrupt_illegal_instruction 0".
REGISTER_DUMP_RE = re.compile(r"^(?P<name>[^.]+?)\s*\.{2,}\s*(?P<value>\S*)$")


def normalize_for_templating(message: str) -> str:
    """Preprocessing used ONLY as Drain3 input. raw_message is never modified."""
    m = REGISTER_DUMP_RE.match(message)
    if m:
        name = re.sub(r"[\s:]+", "_", m.group("name").strip())
        return f"{name} {m.group('value')}".strip()
    return message


def masking_instructions() -> list[MaskingInstruction]:
    """Order matters: paths & hex first, then hardware locations, then IPs, then plain numbers."""
    return [
        MaskingInstruction(r"(?<![\w.])(?:/[\w.\-]+)+/?", "PATH"),
        MaskingInstruction(r"\b0[xX][0-9a-fA-F]+\b", "HEX"),
        MaskingInstruction(r"\bR\d+-M\d+(?:-[A-Z]\w*)*(?::J\d+-U\d+)?\b", "LOC"),
        MaskingInstruction(r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?(?![\d.])", "IP"),
        MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)([\-\+]?\d+)((?=[^A-Za-z0-9])|$)", "NUM"),
    ]


def build_template_miner(sim_th: float, depth: int) -> TemplateMiner:
    """Create a Drain3 miner. Persistence is attached only when saving (see save_drain_state)."""
    config = TemplateMinerConfig()
    config.drain_sim_th = sim_th
    config.drain_depth = depth
    # Note: drain3 applies these with plain str.replace (not regex).
    config.drain_extra_delimiters = ["=", ":", ","]
    config.masking_instructions = masking_instructions()
    config.mask_prefix, config.mask_suffix = "<", ">"
    config.parametrize_numeric_tokens = True
    config.snapshot_compress_state = False  # keep the snapshot human-readable JSON
    return TemplateMiner(persistence_handler=None, config=config)


def load_template_miner(state_file: Path, sim_th: float, depth: int) -> TemplateMiner:
    """Inference-only: restore a trained Drain3 state from disk."""
    if not state_file.exists():
        raise FileNotFoundError(f"Drain3 state not found: {state_file} (train first with --mode train)")
    miner = build_template_miner(sim_th, depth)
    miner.persistence_handler = FilePersistence(str(state_file))
    miner.load_state()
    return miner


def save_drain_state(miner: TemplateMiner, state_file: Path) -> None:
    # Attaching persistence only now avoids drain3 re-saving the whole state on every new cluster.
    miner.persistence_handler = FilePersistence(str(state_file))
    miner.save_state("final snapshot")


def mine_templates(df: pd.DataFrame, miner: TemplateMiner, train: bool) -> pd.DataFrame:
    """
    Assign event_id / event_template / extracted_params to every well-formed line.

    Works on UNIQUE messages only (BGL repeats the same message many times), in two passes:
      pass 1 (train mode): feed each unique message to Drain3 so templates converge;
      pass 2: match each unique message against the FINAL templates, so early lines
              aren't stuck with a template that later got generalised.
    """
    ok = ~df["is_malformed"]
    codes, uniques = pd.factorize(df.loc[ok, "raw_message"], sort=False)
    n_unique = len(uniques)
    print(f"  {ok.sum():,} well-formed lines, {n_unique:,} unique messages")

    normalized = [normalize_for_templating(m) for m in uniques]

    if train:
        for i, msg in enumerate(normalized):
            miner.add_log_message(msg)
            if i and i % 200_000 == 0:
                print(f"  drain3 train: {i:,}/{n_unique:,}", flush=True)

    ids, templates, params = [], [], []
    for msg in normalized:
        cluster = miner.match(msg, full_search_strategy="fallback")
        if cluster is None:  # only possible in inference mode: a log type never seen before
            ids.append("E_UNSEEN")
            templates.append("<UNSEEN TEMPLATE>")
            params.append("[]")
            continue
        template = cluster.get_template()
        extracted = miner.extract_parameters(template, msg, exact_matching=True) or []
        ids.append(f"E{cluster.cluster_id}")
        templates.append(template)
        params.append(json.dumps([p.value for p in extracted]))

    df["event_id"] = None
    df["event_template"] = None
    df["extracted_params"] = None
    df.loc[ok, "event_id"] = pd.Series(ids, dtype="object").to_numpy()[codes]
    df.loc[ok, "event_template"] = pd.Series(templates, dtype="object").to_numpy()[codes]
    df.loc[ok, "extracted_params"] = pd.Series(params, dtype="object").to_numpy()[codes]
    return df


# --------------------------------------------------------------------------- #
# 3. Burst grouping
# --------------------------------------------------------------------------- #

def add_burst_ids(df: pd.DataFrame, gap_seconds: float) -> pd.DataFrame:
    """
    Collapse repeats: consecutive lines with the same (node, event_id) no more than
    `gap_seconds` apart share one burst_id. Uses no labels, so it is a valid feature.
    Malformed lines get burst_id = -1.
    """
    df["burst_id"] = -1
    ok = df.index[~df["is_malformed"]]
    sub = df.loc[ok, ["node", "event_id", "timestamp"]].sort_values(["node", "event_id", "timestamp"], kind="stable")
    new_group = (sub["node"] != sub["node"].shift()) | (sub["event_id"] != sub["event_id"].shift())
    gap = sub["timestamp"].diff().dt.total_seconds()
    new_burst = new_group | (gap > gap_seconds)
    df.loc[sub.index, "burst_id"] = new_burst.cumsum().to_numpy() - 1
    return df


# --------------------------------------------------------------------------- #
# 4. Schema enforcement
# --------------------------------------------------------------------------- #

def enforce_schema(df: pd.DataFrame) -> pd.DataFrame:
    df = df[OUTPUT_COLUMNS].copy()
    df["line_num"] = df["line_num"].astype("int64")
    df["unix_ts"] = df["unix_ts"].astype("Int64")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["burst_id"] = df["burst_id"].astype("int64")
    df["is_anomaly"] = df["is_anomaly"].astype(bool)
    df["is_malformed"] = df["is_malformed"].astype(bool)
    for col in CATEGORY_COLUMNS:
        df[col] = df[col].astype("category")
    for col in ["raw_message", "event_template", "extracted_params", "malformed_reason"]:
        df[col] = df[col].astype("string")
    return df.sort_values("line_num").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 5. Parser accuracy vs Loghub ground truth
# --------------------------------------------------------------------------- #

def grouping_accuracy(df: pd.DataFrame, ground_truth_csv: Path) -> dict[str, float | int]:
    """
    Loghub-style Grouping Accuracy: a line counts as correct only if the set of lines
    in its predicted group equals the set of lines in its ground-truth group.
    Matches on line_num == LineId (works on BGL_2k.log + BGL_2k.log_structured.csv).
    """
    gt = pd.read_csv(ground_truth_csv, usecols=["LineId", "EventId"])
    pred = df.loc[~df["is_malformed"], ["line_num", "event_id"]].astype({"event_id": "object"})
    merged = gt.merge(pred, left_on="LineId", right_on="line_num", how="inner")
    if merged.empty:
        return {"lines_compared": 0, "grouping_accuracy": float("nan")}

    pred_sizes = merged["event_id"].value_counts()
    correct = 0
    for _, group in merged.groupby("EventId"):
        pred_ids = group["event_id"].unique()
        if len(pred_ids) == 1 and pred_sizes[pred_ids[0]] == len(group):
            correct += len(group)
    return {
        "lines_compared": int(len(merged)),
        "gt_templates": int(merged["EventId"].nunique()),
        "pred_templates": int(merged["event_id"].nunique()),
        "grouping_accuracy": correct / len(merged),
    }


# --------------------------------------------------------------------------- #
# 6. Export + report
# --------------------------------------------------------------------------- #

def build_templates_table(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[~df["is_malformed"]]
    table = (
        ok.groupby(["event_id", "event_template"], observed=True)
        .size()
        .reset_index(name="occurrence_count")
        .sort_values("occurrence_count", ascending=False)
    )
    return table


def export_outputs(df: pd.DataFrame, out_dir: Path, skip_csv: bool) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "parquet": out_dir / "bgl_structured.parquet",
        "csv": out_dir / "bgl_structured.csv",
        "templates": out_dir / "bgl_templates.csv",
        "malformed": out_dir / "bgl_malformed.csv",
        "schema": out_dir / "bgl_schema.json",
    }
    df.to_parquet(paths["parquet"], engine="pyarrow", index=False)
    if not skip_csv:
        df.to_csv(paths["csv"], index=False)
    else:
        paths.pop("csv")

    build_templates_table(df).to_csv(paths["templates"], index=False)
    df.loc[df["is_malformed"], ["line_num", "malformed_reason", "raw_message"]].rename(
        columns={"raw_message": "raw_line"}
    ).to_csv(paths["malformed"], index=False)

    schema = {
        "feature_columns": FEATURE_COLUMNS,
        "label_columns_EVALUATION_ONLY": LABEL_COLUMNS,
        "quality_columns": QUALITY_COLUMNS,
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "notes": "Never use label columns as model input. Filter is_malformed == False before modelling.",
    }
    paths["schema"].write_text(json.dumps(schema, indent=2))
    return paths


def print_report(df: pd.DataFrame, stats: ParseStats, elapsed: float,
                 paths: dict[str, Path], gt_result: dict | None) -> None:
    ok = df[~df["is_malformed"]]
    alerts = ok[ok["is_anomaly"]]
    line = "-" * 64
    print(f"\n{line}\nLogPulse BGL parsing report\n{line}")
    print(f"Total lines read         : {stats.total_lines:,}  (blank skipped: {stats.blank_lines:,})")
    print(f"Parsed OK                : {len(ok):,}")
    print(f"Malformed (quarantined)  : {int(df['is_malformed'].sum()):,}  {stats.malformed_reasons or ''}")
    print(f"Unique templates         : {ok['event_id'].nunique():,}")
    if len(ok):
        print(f"Date range               : {ok['timestamp'].min()}  ->  {ok['timestamp'].max()}")
        print(f"Nodes / racks            : {ok['node'].nunique():,} / {ok['rack'].nunique():,}")

    print("\nSeverity distribution:")
    for level, n in ok["level"].value_counts().items():
        print(f"  {level:<8} {n:>10,}  ({n / len(ok):.2%})")

    n_alert = len(alerts)
    print("\nGround truth (evaluation only):")
    print(f"  normal  {len(ok) - n_alert:>10,}")
    print(f"  anomaly {n_alert:>10,}  ({n_alert / max(len(ok), 1):.2%})")
    if n_alert:
        top = alerts["ground_truth_label"].value_counts().head(8)
        print("  top alert categories: " + ", ".join(f"{k}={v:,}" for k, v in top.items() if v))

    print("\nKey findings:")
    fatal = ok[ok["level"] == "FATAL"]
    if len(fatal):
        benign = int((~fatal["is_anomaly"]).sum())
        print(f"  FATAL lines labelled NORMAL : {benign:,} of {len(fatal):,} FATAL lines ({benign / len(fatal):.1%})"
              " -> severity alone is not a reliable anomaly signal")
    if n_alert:
        n_bursts = alerts["burst_id"].nunique()
        print(f"  Alert lines vs distinct bursts : {n_alert:,} lines -> {n_bursts:,} bursts "
              f"({n_alert / n_bursts:.1f} lines per burst on average)")

    if gt_result is not None:
        print("\nParser accuracy vs Loghub ground truth:")
        print(f"  lines compared     : {gt_result['lines_compared']:,}")
        if gt_result["lines_compared"]:
            print(f"  templates (gt/pred): {gt_result['gt_templates']} / {gt_result['pred_templates']}")
            print(f"  grouping accuracy  : {gt_result['grouping_accuracy']:.2%}")

    print("\nOutputs:")
    for name, p in paths.items():
        print(f"  {name:<10} {p}")
    print(f"\nElapsed: {elapsed:.1f}s\n{line}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Parse BGL logs into a structured dataset for LogPulse.")
    p.add_argument("--input", required=True, type=Path, help="Path to BGL_2k.log or BGL.log")
    p.add_argument("--output-dir", required=True, type=Path, help="Directory for outputs")
    p.add_argument("--mode", choices=["train", "infer"], default="train",
                   help="train: mine templates and save Drain3 state; infer: reuse a saved state")
    p.add_argument("--state-file", type=Path, default=None,
                   help="Drain3 state snapshot (default: <output-dir>/drain3_state.json)")
    p.add_argument("--ground-truth", type=Path, default=None,
                   help="Optional Loghub *_structured.csv to measure parser grouping accuracy")
    p.add_argument("--burst-gap", type=float, default=60.0,
                   help="Seconds between repeats of the same event on the same node to count as one burst")
    p.add_argument("--sim-th", type=float, default=0.5, help="Drain similarity threshold")
    p.add_argument("--depth", type=int, default=4, help="Drain parse-tree depth")
    p.add_argument("--skip-csv", action="store_true", help="Skip the large bgl_structured.csv export")
    return p.parse_args(argv)


@dataclass
class PipelineResult:
    df: pd.DataFrame
    stats: ParseStats
    paths: dict[str, Path]
    gt_result: dict | None
    elapsed: float


def _noop(step: str, fraction: float) -> None:  # default progress callback
    print(step, flush=True)


def run_pipeline(
    input_path: Path,
    output_dir: Path,
    mode: str = "train",
    state_file: Path | None = None,
    ground_truth: Path | None = None,
    burst_gap: float = 60.0,
    sim_th: float = 0.5,
    depth: int = 4,
    skip_csv: bool = False,
    progress=_noop,
) -> PipelineResult:
    """Full parsing pipeline. Used by the CLI and the parser agent."""
    state_file = state_file or (output_dir / "drain3_state.json")
    start = time.perf_counter()

    progress(f"[1/5] Reading and parsing headers: {input_path.name}", 0.05)
    stats = ParseStats()
    df = read_and_parse(input_path, stats)
    df = add_location_columns(df)
    df = add_labels(df)

    progress(f"[2/5] Drain3 templating ({mode} mode)", 0.35)
    if mode == "train":
        miner = build_template_miner(sim_th, depth)
    else:
        miner = load_template_miner(state_file, sim_th, depth)
    df = mine_templates(df, miner, train=mode == "train")
    output_dir.mkdir(parents=True, exist_ok=True)
    if mode == "train":
        save_drain_state(miner, state_file)

    progress("[3/5] Grouping bursts", 0.75)
    df = add_burst_ids(df, burst_gap)

    progress("[4/5] Enforcing schema and exporting", 0.85)
    df = enforce_schema(df)
    paths = export_outputs(df, output_dir, skip_csv)
    paths["drain3"] = state_file

    gt_result = None
    if ground_truth is not None:
        progress("[5/5] Measuring parser accuracy against ground truth", 0.95)
        gt_result = grouping_accuracy(df, ground_truth)

    progress("Done", 1.0)
    return PipelineResult(df, stats, paths, gt_result, time.perf_counter() - start)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.input.exists():
        print(f"Input not found: {args.input}", file=sys.stderr)
        return 1
    r = run_pipeline(
        args.input, args.output_dir, mode=args.mode, state_file=args.state_file,
        ground_truth=args.ground_truth, burst_gap=args.burst_gap, sim_th=args.sim_th,
        depth=args.depth, skip_csv=args.skip_csv,
    )
    print_report(r.df, r.stats, r.elapsed, r.paths, r.gt_result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
