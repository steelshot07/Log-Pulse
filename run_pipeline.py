"""
run_pipeline.py - run LogPulse end to end: raw BGL log -> parser -> anomaly -> correlation -> prediction.

    python run_pipeline.py --log data/BGL_2k.log --out out_2k
    python run_pipeline.py --log BGL.log --out out_full
    python run_pipeline.py --log new.log --out out_new --drain-state out_full/drain3_state.json   # reuse templates
"""

from __future__ import annotations

import argparse
from pathlib import Path

from logpulse.parser.parser_agent import ParserAgent
from logpulse.pipeline import build_pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="LogPulse: parser -> anomaly -> correlation -> prediction")
    ap.add_argument("--log", default="data/BGL_2k.log", help="raw BGL log file")
    ap.add_argument("--out", default="out", help="output directory")
    ap.add_argument("--window", default="5m", help="anomaly window size, e.g. 5m, 10m, 1h")
    ap.add_argument("--mode", default="auto", choices=["auto", "train", "infer"], help="Drain3 mode")
    ap.add_argument("--drain-state", default=None, help="saved drain3_state.json (for infer mode)")
    ap.add_argument("--ground-truth", default=None, help="Loghub *_structured.csv to score the parser")
    ap.add_argument("--csv", action="store_true", help="also write the full structured CSV")
    args = ap.parse_args()

    gt = args.ground_truth
    if gt is None and Path(args.log).name == "BGL_2k.log":
        candidate = Path(args.log).with_name("BGL_2k.log_structured.csv")
        gt = str(candidate) if candidate.exists() else None

    def parser_fn(state):
        return ParserAgent(write_csv=args.csv, ground_truth=gt).run(state)

    state = {"log_path": args.log, "output_dir": args.out, "parser_mode": args.mode, "window_size": args.window}
    if args.drain_state:
        state["drain_state_path"] = args.drain_state
    result = build_pipeline(parser_fn=parser_fn).invoke(state)

    ps, ar = result["parse_summary"], result["anomaly_result"]
    acc = ps["evaluation_only"].get("parser_grouping_accuracy")
    print("\n=== 1. PARSER AGENT ===")
    print(f"Lines parsed : {ps['lines_parsed']:,} / {ps['lines_read']:,} (malformed {ps['lines_malformed']:,})")
    print(f"Templates    : {ps['templates']:,}  | Drain3 mode: {result['parser_mode']}"
          + (f" | grouping accuracy {acc:.2%}" if acc is not None else ""))
    print(f"Output       : {result['parsed_path']}")
    for w in result.get("parse_warnings", []):
        print(f"Warning      : {w}")

    print("\n=== 2. ANOMALY AGENT ===")
    print(f"Windows      : {ar['total_windows']:,} ({ar['window_size']}) | anomaly {ar['anomaly_windows']:,} | "
          f"early_warning {ar['early_warning_windows']:,} | benign spikes {ar['benign_volume_spikes']:,}")
    vm = ar.get("validation_metrics", {})
    if vm.get("ground_truth_available"):
        print(f"Detection    : window recall {vm['window_recall']:.1%}, precision {vm['window_precision']:.1%} "
              "(flagged windows vs windows containing labelled alerts)")
    print(f"Outputs      : {result['windows_parquet_path']}\n               {result['anomaly_summary_path']}")
    for a in result["anomalies"][:5]:
        print(f"  - [{a['classification']}] {a['window_start']} score={a['anomaly_score']:.2f} "
              f"errors={a['error_events']} racks={a['top_racks'][:3]}")
    print(f"W1 foundation: {result.get('n_anomaly_events', 0):,} rack/midplane anomaly events; "
          f"splits in {result.get('splits_path')}")

    cs = result["correlation_result"]
    print("\n=== 3. CORRELATION AGENT ===")
    print(f"Incidents    : {cs['incidents']:,} from {cs['error_lines_in_flagged_windows']:,} error lines "
          f"({cs['clues']:,} clues, {cs['links']:,} links)")
    print(f"Scope        : {cs['incidents_by_scope']}")
    print(f"Outputs      : {result['incidents_path']}\n               {result['evidence_graph_path']}")
    for inc in result["incidents"][:3]:
        print(f"  - {inc['incident_id']} {inc['start_time'][:16]}: {inc['explanation']}")

    pr = result["prediction_result"]
    test, high = pr.get("test") or {}, ((pr.get("test") or {}).get("tiers") or {}).get("High", {})
    print("\n=== 4. PREDICTION AGENT ===")
    print(f"Model        : {pr['chosen_model']['family']} | tiers {pr['tier_counts']}")
    if test:
        print(f"Test         : AUC {test.get('auc')} | High precision {high.get('precision')}, "
              f"recall {high.get('recall')}, {high.get('false_alarms_per_day')} false alarms/day")
    latest = (result.get("system_risk") or {}).get("latest") or {}
    if latest:
        print(f"System risk  : {latest.get('level')} at {latest.get('time')} (context only)")
    print(f"Outputs      : {result['risk_forecast_path']}\n               {result['prediction_metrics_path']}")
    for r in result["risk_forecast"][:3]:
        print(f"  - {r['incident_id']} High {r['risk_score']:.2f} [{r['risk_pattern']}]")
    print(f"\nSee more: python -m logpulse.correlation.show --out {args.out}")


if __name__ == "__main__":
    main()
