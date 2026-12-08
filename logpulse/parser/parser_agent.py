"""
parser_agent.py - LogPulse Parser Agent ("the system's eyes", stage 1).

Two ways to use it:

1. Batch (Day 1 / training):  ParserAgent().run(state)
   raw log file -> bgl_structured.parquet + templates + summary + quality warnings.
   Decides on its own whether to TRAIN Drain3 (no saved templates yet) or INFER
   (reuse saved templates so event IDs stay stable for the trained model).

2. Streaming (live demo):  StreamParser(state_file).parse_line(line)
   one raw line -> one structured row, using the saved Drain3 templates only.

LangGraph / plain pipeline:  parser_node(state) -> dict of updated keys.

CLI:
    python -m logpulse.parser.parser_agent --log data/BGL_2k.log --out out_agent
    python -m logpulse.parser.parser_agent --log data/BGL_2k.log --out out_agent --stream 10   # also demo streaming
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from logpulse.parser.parse_bgl import (
    LOCATION_RE,
    TIME_FORMAT,
    PipelineResult,
    load_template_miner,
    normalize_for_templating,
    parse_header,
    run_pipeline,
)
from logpulse.state import LogPulseState

# Quality thresholds the agent checks its own output against.
MAX_MALFORMED_RATE = 0.01   # >1% unparseable lines -> probably wrong file format
MAX_UNSEEN_RATE = 0.05      # >5% unknown templates in infer mode -> templates are stale, retrain
MAX_TEMPLATES = 2000        # far more templates than expected -> masking/threshold likely off


# --------------------------------------------------------------------------- #
# Batch agent
# --------------------------------------------------------------------------- #

class ParserAgent:
    """Parses a whole log file and reports what it found and what looks wrong."""

    name = "parser"

    def __init__(self, burst_gap: float = 60.0, sim_th: float = 0.5, depth: int = 4,
                 write_csv: bool = False, ground_truth: str | None = None) -> None:
        self.burst_gap = burst_gap
        self.sim_th = sim_th
        self.depth = depth
        self.write_csv = write_csv
        self.ground_truth = Path(ground_truth) if ground_truth else None

    # ---- decision: train or infer ----
    @staticmethod
    def choose_mode(requested: str, state_file: Path) -> str:
        if requested in ("train", "infer"):
            return requested
        return "infer" if state_file.exists() else "train"

    def run(self, state: LogPulseState) -> dict[str, Any]:
        log_path = Path(state["log_path"])
        if not log_path.is_file():
            raise FileNotFoundError(f"Parser agent: log file not found: {log_path}")
        out_dir = Path(state.get("output_dir", "logpulse_out"))
        state_file = Path(state.get("drain_state_path") or out_dir / "drain3_state.json")
        mode = self.choose_mode(state.get("parser_mode", "auto"), state_file)

        result = run_pipeline(
            log_path, out_dir, mode=mode, state_file=state_file, ground_truth=self.ground_truth,
            burst_gap=self.burst_gap, sim_th=self.sim_th, depth=self.depth,
            skip_csv=not self.write_csv, progress=lambda msg, _: print(f"[parser] {msg}", flush=True),
        )

        summary = build_summary(result, mode, log_path)
        warnings = quality_checks(summary, mode)
        summary_path = out_dir / "parse_summary.json"
        summary_path.write_text(json.dumps({**summary, "warnings": warnings}, indent=2, default=str))

        return {
            "parser_mode": mode,
            "drain_state_path": str(state_file),
            "parsed_path": str(result.paths["parquet"]),
            "templates_path": str(result.paths["templates"]),
            "parse_summary": summary,
            "parse_warnings": warnings,
        }


def build_summary(result: PipelineResult, mode: str, log_path: Path) -> dict[str, Any]:
    """Compact, JSON-safe facts about the parse. Label-derived facts live under 'evaluation_only'."""
    df = result.df
    ok = df[~df["is_malformed"]]
    alerts = ok[ok["is_anomaly"]]
    fatal = ok[ok["level"] == "FATAL"]

    top_templates = (ok.groupby(["event_id", "event_template"], observed=True).size()
                       .sort_values(ascending=False).head(10))
    tpl_share = ok.groupby("event_id", observed=True)["is_anomaly"].mean()

    summary: dict[str, Any] = {
        "log_file": str(log_path),
        "mode": mode,
        "lines_read": result.stats.total_lines,
        "lines_parsed": int(len(ok)),
        "lines_malformed": int(df["is_malformed"].sum()),
        "malformed_reasons": result.stats.malformed_reasons,
        "templates": int(ok["event_id"].nunique()),
        "unseen_template_lines": int((ok["event_id"] == "E_UNSEEN").sum()),
        "time_range": [str(ok["timestamp"].min()), str(ok["timestamp"].max())] if len(ok) else None,
        "nodes": int(ok["node"].nunique()),
        "racks": int(ok["rack"].nunique()),
        "levels": {str(k): int(v) for k, v in ok["level"].value_counts().items() if v},
        "components": {str(k): int(v) for k, v in ok["component"].value_counts().items() if v},
        "top_templates": [
            {"event_id": str(e), "template": str(t), "lines": int(n)} for (e, t), n in top_templates.items()
        ],
        "parse_seconds": round(result.elapsed, 2),
        "evaluation_only": {
            "alert_lines": int(len(alerts)),
            "alert_rate": round(len(alerts) / max(len(ok), 1), 5),
            "alert_bursts": int(alerts["burst_id"].nunique()),
            "alert_categories": {str(k): int(v) for k, v in
                                 alerts["ground_truth_label"].value_counts().head(10).items() if v},
            "fatal_lines": int(len(fatal)),
            "fatal_labelled_normal": int((~fatal["is_anomaly"]).sum()),
            "templates_always_alert": int((tpl_share == 1).sum()),
            "templates_mixed": int(((tpl_share > 0) & (tpl_share < 1)).sum()),
            "templates_never_alert": int((tpl_share == 0).sum()),
            "parser_grouping_accuracy": (result.gt_result or {}).get("grouping_accuracy"),
        },
    }
    return summary


def quality_checks(summary: dict[str, Any], mode: str) -> list[str]:
    """The agent checks its own output and says what looks wrong, instead of failing silently."""
    warnings: list[str] = []
    total = max(summary["lines_parsed"] + summary["lines_malformed"], 1)
    bad_rate = summary["lines_malformed"] / total
    if bad_rate > MAX_MALFORMED_RATE:
        warnings.append(f"{bad_rate:.1%} of lines are malformed ({summary['malformed_reasons']}); "
                        "check the file is really a BGL log.")
    if mode == "infer":
        unseen_rate = summary["unseen_template_lines"] / max(summary["lines_parsed"], 1)
        if unseen_rate > MAX_UNSEEN_RATE:
            warnings.append(f"{unseen_rate:.1%} of lines match no known template; "
                            "the saved templates look stale, consider re-running in train mode.")
    if summary["templates"] > MAX_TEMPLATES:
        warnings.append(f"{summary['templates']:,} templates is unusually high for BGL; "
                        "masking rules or the similarity threshold may need tuning.")
    if summary["lines_parsed"] == 0:
        warnings.append("No lines could be parsed.")
    if summary["evaluation_only"]["alert_lines"] == 0:
        warnings.append("No ground-truth alert labels in this file; detector accuracy can't be evaluated on it.")
    acc = summary["evaluation_only"]["parser_grouping_accuracy"]
    if acc is not None and acc < 0.9:
        warnings.append(f"Parser grouping accuracy is only {acc:.1%} against ground truth.")
    return warnings


def parser_node(state: LogPulseState) -> dict[str, Any]:
    """LangGraph-compatible node: returns only the keys the parser updates."""
    return ParserAgent().run(state)


# --------------------------------------------------------------------------- #
# Streaming parser (live demo)
# --------------------------------------------------------------------------- #

class StreamParser:
    """
    Parses ONE raw line at a time with saved Drain3 templates (infer only, nothing is retrained),
    so event IDs match the ones the detector was trained on. Keeps burst state in memory.
    """

    def __init__(self, state_file: str | Path, burst_gap: float = 60.0,
                 sim_th: float = 0.5, depth: int = 4, cache_size: int = 200_000) -> None:
        self.miner = load_template_miner(Path(state_file), sim_th, depth)
        self.burst_gap = burst_gap
        self.cache_size = cache_size
        self._cache: dict[str, tuple[str, str, str]] = {}
        self._last_burst: dict[tuple[str, str], tuple[int, float]] = {}
        self._next_burst = 0
        self.lines_seen = 0

    def _template(self, message: str) -> tuple[str, str, str]:
        hit = self._cache.get(message)
        if hit:
            return hit
        normalized = normalize_for_templating(message)
        cluster = self.miner.match(normalized, full_search_strategy="fallback")
        if cluster is None:
            out = ("E_UNSEEN", "<UNSEEN TEMPLATE>", "[]")
        else:
            template = cluster.get_template()
            params = self.miner.extract_parameters(template, normalized, exact_matching=True) or []
            out = (f"E{cluster.cluster_id}", template, json.dumps([p.value for p in params]))
        if len(self._cache) >= self.cache_size:
            self._cache.clear()
        self._cache[message] = out
        return out

    def _burst(self, node: str, event_id: str, unix_ts: float) -> int:
        key = (node, event_id)
        prev = self._last_burst.get(key)
        if prev and unix_ts - prev[1] <= self.burst_gap:
            burst_id = prev[0]
        else:
            burst_id, self._next_burst = self._next_burst, self._next_burst + 1
        self._last_burst[key] = (burst_id, unix_ts)
        return burst_id

    def parse_line(self, line: str, line_num: int | None = None) -> dict[str, Any]:
        """Same columns as bgl_structured.parquet. Never raises on bad input."""
        self.lines_seen += 1
        line_num = line_num if line_num is not None else self.lines_seen
        line = line.rstrip("\r\n")
        header, message, reason = parse_header(line)
        timestamp = unix_ts = None
        if header is not None:
            try:
                unix_ts = int(header[1])
                timestamp = datetime.strptime(header[4], TIME_FORMAT)
            except ValueError:
                reason = "bad_unix_timestamp" if unix_ts is None else "bad_time"
        if header is None or reason:
            return {"line_num": line_num, "raw_message": line, "is_malformed": True,
                    "malformed_reason": reason, "event_id": None, "is_anomaly": False}

        label, _, _, node, _, _, typ, component, level = header
        loc = LOCATION_RE.match(node)
        rack = loc.group("rack") if loc else None
        midplane = f"{rack}-{loc.group('mid')}" if loc and loc.group("mid") else None
        nodecard = f"{midplane}-{loc.group('card')}" if midplane and loc.group("card") else None
        event_id, template, params = self._template(message)
        return {
            "line_num": line_num, "timestamp": timestamp, "unix_ts": unix_ts,
            "node": node, "rack": rack, "midplane": midplane, "nodecard": nodecard,
            "type": typ, "component": component, "level": level, "raw_message": message,
            "event_id": event_id, "event_template": template, "extracted_params": params,
            "burst_id": self._burst(node, event_id, unix_ts),
            "is_malformed": False, "malformed_reason": None,
            # evaluation only - never feed these to the detector
            "ground_truth_label": label, "is_anomaly": label != "-",
        }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser(description="Run the LogPulse parser agent.")
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", default="logpulse_out")
    ap.add_argument("--mode", default="auto", choices=["auto", "train", "infer"])
    ap.add_argument("--state-file", default=None)
    ap.add_argument("--ground-truth", default=None)
    ap.add_argument("--csv", action="store_true", help="also write the full CSV")
    ap.add_argument("--stream", type=int, default=0, help="after parsing, stream-parse the first N lines")
    args = ap.parse_args()

    state: LogPulseState = {"log_path": args.log, "output_dir": args.out, "parser_mode": args.mode}
    if args.state_file:
        state["drain_state_path"] = args.state_file
    update = ParserAgent(write_csv=args.csv, ground_truth=args.ground_truth).run(state)
    state.update(update)

    s = state["parse_summary"]
    print(f"\n[parser] mode={state['parser_mode']}  parsed={s['lines_parsed']:,}  "
          f"malformed={s['lines_malformed']:,}  templates={s['templates']:,}")
    print(f"[parser] -> {state['parsed_path']}")
    for w in state["parse_warnings"]:
        print(f"[parser] WARNING: {w}")

    if args.stream:
        sp = StreamParser(state["drain_state_path"])
        with open(args.log, encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh, start=1):
                if i > args.stream:
                    break
                r = sp.parse_line(line, i)
                print(f"  stream {i:>4}  {r.get('node', '-'):<22} {r.get('event_id')!s:<9} "
                      f"burst={r.get('burst_id', '-')!s:<5} {str(r.get('raw_message'))[:60]}")


if __name__ == "__main__":
    main()
