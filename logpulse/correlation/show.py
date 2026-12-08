"""
show.py - read the correlation agent's output in the terminal.

    python -m logpulse.correlation.show --out out_2k                      # summary + top 10 incidents
    python -m logpulse.correlation.show --out out_2k --top 20 --sort lines
    python -m logpulse.correlation.show --out out_2k --scope system_wide  # only one scope
    python -m logpulse.correlation.show --out out_2k --incident INC-00009 # one incident in full
    python -m logpulse.correlation.show --out out_2k --csv incidents.csv  # open in Excel

`--out` is the folder you gave run_pipeline.py. The raw root-cause line is read from the original
log file (taken from the parser's parse_summary.json, or pass --log).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

SORTS = {
    "score": lambda i: (-i["peak_anomaly_score"], -i["error_lines"]),
    "lines": lambda i: -i["error_lines"],
    "midplanes": lambda i: -i["midplanes_count"],
    "time": lambda i: i["start_time"],
}


def raw_line(log_path: Path | None, line_id: int) -> str | None:
    if not log_path or not log_path.is_file():
        return None
    with log_path.open(encoding="utf-8", errors="replace") as fh:
        line = next(itertools.islice(fh, line_id - 1, line_id), None)
    return line.rstrip("\r\n") if line else None


def print_summary(summary: dict) -> None:
    print("CORRELATION SUMMARY")
    print(f"  error lines in flagged windows : {summary['error_lines_in_flagged_windows']:,}")
    print(f"  clues / links                  : {summary['clues']:,} / {summary['links']:,}")
    print(f"  incidents                      : {summary['incidents']:,}")
    print(f"  by scope                       : {summary['incidents_by_scope']}")
    print("  most common root causes:")
    for r in summary["top_root_causes"][:5]:
        print(f"    {r['incidents']:>5}  {r['template'][:80]}")


def print_list(incidents: list[dict], top: int) -> None:
    print(f"\nTOP {min(top, len(incidents))} INCIDENTS")
    print(f"  {'id':<10} {'start':<17} {'scope':<14} {'kind':<18} {'conf':<6} {'lines':>8}")
    for i in incidents[:top]:
        print(f"  {i['incident_id']:<10} {i['start_time'][:16]:<17} {i['scope']:<14} {i['kind']:<18} "
              f"{i['root_cause']['confidence']:<6} {i['error_lines']:>8,}")
        print(f"             {i['explanation']}")


def print_incident(i: dict, log_path: Path | None) -> None:
    rc = i["root_cause"]
    print(f"\n{i['incident_id']}  {i['start_time']}  ->  {i['end_time']}  ({i['duration_minutes']} min)")
    print(f"  {i['explanation']}")
    print(f"\n  kind {i['kind']} | scope {i['scope']} | {i['error_lines']:,} error lines "
          f"({i['fatal_events']:,} FATAL) | {i['clues']} clues | {i['flagged_windows']} flagged windows | "
          f"peak score {i['peak_anomaly_score']}")
    print(f"  where : {i['nodes_count']} nodes, {i['midplanes_count']} midplanes, racks {', '.join(i['racks']) or '-'}")
    print(f"  links : {i['links'] or 'none'}")
    print(f"\n  ROOT CAUSE  line {rc['line_id']}  {rc['time']}  {rc['node']}  {rc['service']} {rc['level']}")
    print(f"    template   : {rc['template']}")
    line = raw_line(log_path, rc["line_id"])
    print(f"    raw line   : {line if line else rc['message']}")
    print(f"    confidence : {rc['confidence']} ({rc['confidence_reason']}); "
          f"racks tied for first: {', '.join(rc['racks_tied_for_first']) or '-'}")
    for k, v in rc["evidence"].items():
        print(f"    {k:<29}: {v}")
    print("\n  TIMELINE (first clues)")
    for t in i["timeline"]:
        print(f"    {t['time'][11:23]}  {t['place']:<8} {t['service']:<9} {t['event_id']:<6} "
              f"x{t['lines']:<5} line {t['first_line_id']:<8} {t['template'][:60]}")


def write_csv(incidents: list[dict], path: Path) -> None:
    cols = ["incident_id", "start_time", "end_time", "duration_minutes", "kind", "scope", "error_lines",
            "fatal_events", "nodes_count", "midplanes_count", "peak_anomaly_score", "explanation"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols + ["root_line_id", "root_service", "root_level", "root_template", "confidence",
                           "racks_tied_for_first", "racks"])
        for i in incidents:
            rc = i["root_cause"]
            w.writerow([i[c] for c in cols] + [rc["line_id"], rc["service"], rc["level"], rc["template"],
                                               rc["confidence"], " ".join(rc["racks_tied_for_first"]),
                                               " ".join(i["racks"])])


def main() -> None:
    ap = argparse.ArgumentParser(description="Show the correlation agent's incidents")
    ap.add_argument("--out", required=True, help="output folder given to run_pipeline.py")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--sort", choices=list(SORTS), default="score")
    ap.add_argument("--scope", default=None, help="node, midplane, rack, multi_rack, system_wide, system_service")
    ap.add_argument("--incident", default=None, help="show one incident in full, e.g. INC-00009")
    ap.add_argument("--log", default=None, help="raw log file, to print the root cause's original line")
    ap.add_argument("--csv", default=None, help="write all (filtered) incidents to this CSV file")
    args = ap.parse_args()

    out = Path(args.out)
    corr = out / "correlation"
    if not (corr / "incidents.json").exists():
        sys.exit(f"No incidents found in {corr}. Run: python run_pipeline.py --log <log> --out {out}")
    incidents = json.loads((corr / "incidents.json").read_text(encoding="utf-8"))
    summary = json.loads((corr / "correlation_summary.json").read_text(encoding="utf-8"))
    log_path = Path(args.log) if args.log else None
    if log_path is None and (out / "parse_summary.json").exists():
        log_path = Path(json.loads((out / "parse_summary.json").read_text(encoding="utf-8"))["log_file"])

    if args.incident:
        match = [i for i in incidents if i["incident_id"] == args.incident.upper()]
        if not match:
            sys.exit(f"{args.incident} not found ({len(incidents)} incidents, INC-00001 to {incidents[-1]['incident_id']})")
        print_incident(match[0], log_path)
        return

    if args.scope:
        incidents = [i for i in incidents if i["scope"] == args.scope]
    incidents = sorted(incidents, key=SORTS[args.sort])
    if args.csv:
        write_csv(incidents, Path(args.csv))
        print(f"Wrote {len(incidents):,} incidents to {args.csv}")
        return
    print_summary(summary)
    print_list(incidents, args.top)
    if incidents:
        print(f"\nOne incident in full: python -m logpulse.correlation.show --out {out} "
              f"--incident {incidents[0]['incident_id']}")


if __name__ == "__main__":
    main()
