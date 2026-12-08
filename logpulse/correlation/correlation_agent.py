"""
correlation_agent.py - LogPulse Correlation Agent: connect clues into incidents and find root causes.

Input : the anomaly agent's outputs
          parsed_logs.parquet      (one row per log line, anomaly schema)
          anomaly_windows.parquet  (one row per window, with classification)
Output: incidents.json, evidence_graph.json, correlation_summary.json

How it works
  1. Clues      Take ERROR-or-worse lines inside windows flagged `anomaly` or `early_warning`.
                Group them into clues: one event type (event_id) on one midplane in one window.
                Lines with no hardware location (system services such as MMCS) use place "SYSTEM".
  2. Links      Two clues are linked when they are close in time (gap <= link_gap_minutes)
                AND share something:
                  same_node / same_midplane   same place
                  same_rack                   different midplanes in one rack
                  same_event                  same event type on different midplanes (spreading)
                  kernel_then_app             a KERNEL clue followed within cascade_minutes by an
                                              APP clue on the same midplane or rack
                Linking uses sort-and-sweep per key, so it scales to the full 4.7M-line log.
  3. Incidents  Connected clues form one incident (union-find). Incidents longer than
                max_incident_hours are cut into consecutive parts so one busy day cannot
                swallow everything.
  4. Root cause The earliest clue whose event type is RARE (appears in few windows overall) and
                at ERROR or worse; if no rare clue exists, the earliest clue. Reported with the
                exact line_id (= parser line_num) of its first line, plus the evidence behind
                the choice instead of an invented confidence number.

LogPulse integration changes (vs the teammate's standalone version):
  - No look-ahead in rarity: with `baseline_until` (the end of the train split) an event type's window share is
    counted only over windows before that time, so a root cause is never chosen using future data.
  - Storm links: all located clues of one window where >= storm_min_midplanes midplanes show errors are linked
    ("same_storm_window"). A system-wide burst becomes one incident instead of several overlapping ones.
  - incident_lines.parquet: line_id -> incident_id for every ERROR+ line in a clue (evidence lookups, evaluation).

Labels (`label`, `is_alert`) are never read here; they are used only by evaluation scripts.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

SYSTEM = "SYSTEM"
SEVERITY_NAME = {40: "ERROR", 50: "SEVERE", 60: "FATAL", 70: "FAILURE"}


@dataclass
class CorrelationConfig:
    link_gap_minutes: float = 30.0       # max quiet time between two linked clues (15 fragments BGL bursts)
    cascade_minutes: float = 5.0         # KERNEL -> APP within this counts as kernel_then_app
    max_incident_hours: float = 6.0      # longer chains are cut into consecutive incidents
    min_severity: int = 40               # ERROR and worse
    rare_window_share: float = 0.05      # event type in <= 5% of all windows counts as rare
    system_wide_midplanes: int = 10      # >= this many midplanes = system-wide
    timeline_entries: int = 12
    max_edges_per_incident: int = 40
    max_state_incidents: int = 50        # how many incidents go into the pipeline state
    tie_seconds: float = 60.0            # racks first seen within this of the earliest rack are "tied"
    baseline_until: str | None = None    # rarity counted only on windows before this (train end); None = all
    storm_min_midplanes: int = 10        # link all clues of a window with >= this many midplanes; 0 = off


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n)

    def find(self, i: int) -> int:
        p = self.parent
        root = i
        while p[root] != root:
            root = p[root]
        while p[i] != root:
            p[i], i = root, p[i]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _window_minutes(win: pl.DataFrame) -> int:
    if "window_end" in win.columns and win.height:
        return max(1, int(round((win["window_end"][0] - win["window_start"][0]).total_seconds() / 60)))
    return 5


def scope_of(n_nodes: int, midplanes: set[str], racks: set[str], system_wide_midplanes: int) -> str:
    if not midplanes:
        return "system_service"
    if len(midplanes) >= system_wide_midplanes:
        return "system_wide"
    if len(racks) > 1:
        return "multi_rack"
    if len(midplanes) > 1:
        return "rack"
    if n_nodes > 1:
        return "midplane"
    return "node"


class CorrelationAgent:
    name = "correlation"

    def __init__(self, config: CorrelationConfig | None = None) -> None:
        self.cfg = config or CorrelationConfig()

    # ------------------------------------------------------------------ #
    # 1. clues
    # ------------------------------------------------------------------ #
    def build_clues(self, logs_path: Path, win: pl.DataFrame) -> tuple[pl.DataFrame, int]:
        minutes = _window_minutes(win)
        every = f"{minutes}m"
        flagged = win.filter(pl.col("classification").is_in(["anomaly", "early_warning"])).select(
            pl.col("window_start").alias("window"), "anomaly_score", "classification")

        lf = pl.scan_parquet(logs_path).filter(pl.col("timestamp").is_not_null()).with_columns(
            pl.col("timestamp").dt.truncate(every).alias("window"))
        # rarity: share of windows in which an event type appears (label-free, like IDF). Only windows before
        # baseline_until count, so the root cause never depends on the future; types never seen before are rare (0).
        ref_lf, ref_win = lf, win
        if self.cfg.baseline_until:
            cut = datetime.fromisoformat(self.cfg.baseline_until)
            ref_lf, ref_win = lf.filter(pl.col("timestamp") < cut), win.filter(pl.col("window_start") < cut)
        n_windows = max(ref_win.height, 1)
        rarity = ref_lf.group_by("event_id").agg((pl.col("window").n_unique() / n_windows).alias("window_share"))

        lines = (
            lf.filter(pl.col("severity_rank") >= self.cfg.min_severity)
            .join(flagged.lazy(), on="window", how="inner")
            .with_columns(
                pl.col("resource").str.extract(r"^(R\d+-M\d+)", 1).fill_null(SYSTEM).alias("midplane"),
            )
            .with_columns(
                pl.when(pl.col("midplane") == SYSTEM).then(pl.lit(SYSTEM))
                .otherwise(pl.col("midplane").str.extract(r"^(R\d+)", 1)).alias("rack_key"),
            )
        )
        clues = (
            lines.sort("timestamp", "line_id")
            .group_by(["window", "midplane", "event_id"], maintain_order=True)
            .agg(
                pl.col("timestamp").min().alias("start"),
                pl.col("timestamp").max().alias("end"),
                pl.len().alias("lines"),
                pl.col("line_id").first().alias("first_line_id"),
                pl.col("resource").first().alias("first_node"),
                pl.col("resource").n_unique().alias("n_nodes"),
                pl.col("resource").unique().alias("nodes"),
                pl.col("rack_key").first().alias("rack"),
                pl.col("service").first().alias("service"),
                pl.col("severity_rank").max().alias("severity"),
                (pl.col("severity_rank") >= 60).sum().alias("fatal_lines"),
                pl.col("event_template").first().alias("template"),
                pl.col("message").first().alias("message"),
                pl.col("anomaly_score").first().alias("window_score"),
                pl.col("classification").first().alias("classification"),
            )
            .join(rarity, on="event_id", how="left")
            .with_columns(pl.col("window_share").fill_null(0.0))
            .sort("start", "first_line_id")
            .collect()
        )
        return clues, minutes

    # ------------------------------------------------------------------ #
    # 2. links
    # ------------------------------------------------------------------ #
    def link(self, clues: pl.DataFrame) -> tuple[_UnionFind, list[tuple[int, int, str, float]]]:
        n = clues.height
        uf = _UnionFind(n)
        edges: list[tuple[int, int, str, float]] = []
        if n == 0:
            return uf, edges
        start = clues["start"].dt.epoch("us").to_numpy() / 1e6
        end = clues["end"].dt.epoch("us").to_numpy() / 1e6
        mid = clues["midplane"].to_numpy()
        rack = clues["rack"].to_numpy()
        event = clues["event_id"].to_numpy()
        node = clues["first_node"].to_numpy()
        service = clues["service"].to_numpy()
        gap = self.cfg.link_gap_minutes * 60
        cascade = self.cfg.cascade_minutes * 60

        def sweep(keys: np.ndarray, relation_for, skip_key: np.ndarray | None = None) -> None:
            order = np.lexsort((start, keys))
            k_sorted = keys[order]
            bounds = np.flatnonzero(np.r_[True, k_sorted[1:] != k_sorted[:-1], True])
            for a, b in zip(bounds[:-1], bounds[1:]):
                idx = order[a:b]
                if len(idx) < 2:
                    continue
                run_end, prev = end[idx[0]], idx[0]
                for j in idx[1:]:
                    g = start[j] - run_end
                    if g <= gap:
                        uf.union(prev, j)
                        if skip_key is None or skip_key[prev] != skip_key[j]:
                            edges.append((int(prev), int(j), relation_for(prev, j), float(max(g, 0.0))))
                    if end[j] >= run_end:
                        run_end, prev = end[j], j

        def place_relation(i: int, j: int) -> str:
            if service[i] == "KERNEL" and service[j] == "APP" and start[j] - start[i] <= cascade:
                return "kernel_then_app"
            return "same_node" if node[i] == node[j] else "same_midplane"

        def rack_relation(i: int, j: int) -> str:
            if service[i] == "KERNEL" and service[j] == "APP" and start[j] - start[i] <= cascade:
                return "kernel_then_app"
            return "same_rack"

        sweep(mid, place_relation)                                          # same node / midplane
        located = rack != SYSTEM
        if located.any():                                                   # same rack, other midplane
            keys = np.where(located, rack, np.array([f"__sys{i}" for i in range(n)], dtype=object))
            sweep(keys, rack_relation, skip_key=mid)
        sweep(event, lambda i, j: "same_event", skip_key=mid)               # same event, other place

        # storm: one window with errors on many midplanes is one system-wide event, not many incidents
        if self.cfg.storm_min_midplanes:
            storms = (clues.with_row_index("i").filter(pl.col("midplane") != SYSTEM)
                           .group_by("window").agg(pl.col("midplane").n_unique().alias("m"), pl.col("i"))
                           .filter(pl.col("m") >= self.cfg.storm_min_midplanes))
            for idx in storms["i"].to_list():
                first = min(idx, key=lambda k: start[k])
                for j in idx:
                    if j != first and uf.find(j) != uf.find(first):
                        uf.union(first, j)
                        edges.append((int(first), int(j), "same_storm_window", float(max(start[j] - start[first], 0.0))))
        return uf, edges

    # ------------------------------------------------------------------ #
    # 3 + 4. incidents and root causes
    # ------------------------------------------------------------------ #
    def build_incidents(self, clues: pl.DataFrame, uf: _UnionFind,
                        edges: list[tuple[int, int, str, float]]) -> tuple[list[dict], np.ndarray]:
        n = clues.height
        if n == 0:
            return [], np.array([], dtype=int)
        comp = np.array([uf.find(i) for i in range(n)])
        start = clues["start"].to_list()
        start_s = clues["start"].dt.epoch("us").to_numpy() / 1e6
        end_s = clues["end"].dt.epoch("us").to_numpy() / 1e6
        max_span = self.cfg.max_incident_hours * 3600

        # assign incident ids in time order, cutting over-long chains
        incident_of = np.full(n, -1)
        order = np.argsort(start_s, kind="stable")
        open_comp: dict[int, tuple[int, float]] = {}
        next_id = 0
        for i in order:
            c = comp[i]
            cur = open_comp.get(c)
            if cur is None or start_s[i] - cur[1] > max_span:
                open_comp[c] = (next_id, start_s[i])
                next_id += 1
            incident_of[i] = open_comp[c][0]

        cols = {c: clues[c].to_list() for c in ["midplane", "rack", "event_id", "first_node", "nodes", "service",
                                                 "severity", "template", "message", "lines", "first_line_id",
                                                 "window", "window_score", "window_share", "end", "fatal_lines",
                                                 "classification"]}
        members: dict[int, list[int]] = {}
        for i in order:
            members.setdefault(int(incident_of[i]), []).append(int(i))
        inc_edges: dict[int, list[tuple[int, int, str, float]]] = {}
        for e in edges:
            a, b = e[0], e[1]
            if incident_of[a] == incident_of[b]:
                inc_edges.setdefault(int(incident_of[a]), []).append(e)

        incidents = []
        for inc, idx in members.items():
            mids = {cols["midplane"][i] for i in idx} - {SYSTEM}
            racks = {cols["rack"][i] for i in idx} - {SYSTEM}
            nodes: set[str] = set()
            for i in idx:
                nodes.update(cols["nodes"][i] or [])
            nodes.discard("UNKNOWN")
            share = [cols["window_share"][i] if cols["window_share"][i] is not None else 1.0 for i in idx]
            rare = [i for i, s in zip(idx, share) if s <= self.cfg.rare_window_share]
            root = rare[0] if rare else idx[0]
            others = [start_s[i] for i in idx if cols["event_id"][i] != cols["event_id"][root]]
            first_other = min(others) if others else None
            root_event_lines = sum(cols["lines"][i] for i in idx if cols["event_id"][i] == cols["event_id"][root])
            total_lines = int(sum(cols["lines"][i] for i in idx))
            e_list = inc_edges.get(inc, [])
            rel = Counter(e[2] for e in e_list)
            windows = {cols["window"][i] for i in idx}
            root_share = share[idx.index(root)]
            kind = "anomaly" if any(cols["classification"][i] == "anomaly" for i in idx) else "early_warning_only"
            fatal = int(sum(cols["fatal_lines"][i] for i in idx))
            confidence, tied, reason = self.rack_confidence(idx, cols["rack"], start_s)
            scope = scope_of(len(nodes), mids, racks, self.cfg.system_wide_midplanes)

            incidents.append({
                "_key": inc,
                "incident_id": None,  # filled after sorting
                "start_time": start[idx[0]].isoformat(),
                "end_time": max(cols["end"][i] for i in idx).isoformat(),
                "duration_minutes": round((max(end_s[i] for i in idx) - start_s[idx[0]]) / 60, 2),
                "kind": kind,
                "scope": scope,
                "error_lines": total_lines,
                "fatal_events": fatal,
                "clues": len(idx),
                "flagged_windows": len(windows),
                "peak_anomaly_score": round(max(float(cols["window_score"][i] or 0) for i in idx), 3),
                "nodes_count": len(nodes),
                "midplanes_count": len(mids),
                "racks": sorted(racks),
                "midplanes": sorted(mids)[:20],
                "services": [s for s, _ in Counter(cols["service"][i] for i in idx).most_common()],
                "first_location": cols["midplane"][idx[0]],
                "root_cause": {
                    "line_id": int(cols["first_line_id"][root]),
                    "time": start[root].isoformat(),
                    "node": cols["first_node"][root],
                    "midplane": cols["midplane"][root],
                    "rack": cols["rack"][root],
                    "service": cols["service"][root],
                    "level": SEVERITY_NAME.get(int(cols["severity"][root]), str(cols["severity"][root])),
                    "event_id": cols["event_id"][root],
                    "template": cols["template"][root],
                    "message": (cols["message"][root] or "")[:240],
                    "evidence": {
                        "basis": "earliest rare error" if rare else "earliest error (no rare event type)",
                        "is_first_event": bool(root == idx[0]),
                        "seconds_before_other_events": (round(first_other - start_s[root], 1)
                                                        if first_other is not None else None),
                        "event_type_window_share": round(float(root_share), 5),
                        "share_of_incident_lines": round(root_event_lines / max(total_lines, 1), 4),
                    },
                    "confidence": confidence,
                    "racks_tied_for_first": tied,
                    "confidence_reason": reason,
                },
                "explanation": self.explain(idx, root, cols, start_s, scope, confidence, tied, mids),
                "links": dict(rel),
                "timeline": [
                    {"time": start[i].isoformat(), "place": cols["midplane"][i], "node": cols["first_node"][i],
                     "service": cols["service"][i], "event_id": cols["event_id"][i],
                     "template": (cols["template"][i] or "")[:100], "lines": int(cols["lines"][i]),
                     "first_line_id": int(cols["first_line_id"][i])}
                    for i in idx[: self.cfg.timeline_entries]
                ],
                "evidence_edges": [
                    {"from": f"C{a}", "to": f"C{b}", "relation": r, "gap_seconds": round(g, 1)}
                    for a, b, r, g in e_list[: self.cfg.max_edges_per_incident]
                ],
            })

        incidents.sort(key=lambda x: (x["start_time"], x["_key"]))
        final = {}
        for k, x in enumerate(incidents, start=1):
            x["incident_id"] = f"INC-{k:05d}"
            final[x.pop("_key")] = x["incident_id"]
        final_ids = np.array([final[int(incident_of[i])] for i in range(n)], dtype=object)
        return incidents, final_ids

    # ------------------------------------------------------------------ #
    # confidence + explanation
    # ------------------------------------------------------------------ #
    def rack_confidence(self, idx: list[int], rack: list, start_s: np.ndarray) -> tuple[str, list[str], str]:
        """How clearly one rack started first: high = one rack, medium = 2-3 tied, low = more tied."""
        first: dict[str, float] = {}
        for i in idx:
            r = rack[i]
            if r != SYSTEM and (r not in first or start_s[i] < first[r]):
                first[r] = start_s[i]
        if not first:
            return "low", [], "no hardware location to compare"
        earliest = min(first.values())
        tied = sorted(r for r, t in first.items() if t - earliest <= self.cfg.tie_seconds)
        secs = int(self.cfg.tie_seconds)
        if len(tied) == 1:
            why = ("only one rack involved" if len(first) == 1
                   else f"{tied[0]} showed errors more than {secs}s before any other rack")
            return "high", tied, why
        level = "medium" if len(tied) <= 3 else "low"
        return level, tied, f"{len(tied)} racks first showed errors within {secs}s of each other"

    @staticmethod
    def explain(idx: list[int], root: int, cols: dict, start_s: np.ndarray, scope: str,
                confidence: str, tied: list[str], mids: set[str]) -> str:
        """One readable line for the advisor and dashboard."""
        lvl = SEVERITY_NAME.get(int(cols["severity"][root]), str(cols["severity"][root]))
        where = cols["midplane"][root] if cols["midplane"][root] != SYSTEM else "a system service"
        tpl = re.sub(r"\s+", " ", (cols["template"][root] or "").replace("<*>", " ")).strip()
        parts = [f"Started on {where} ({cols['service'][root]} {lvl}, line {cols['first_line_id'][root]}: "
                 f"'{tpl[:60]}')"]
        same = [i for i in idx if cols["event_id"][i] == cols["event_id"][root]
                and cols["midplane"][i] not in (cols["midplane"][root], SYSTEM)]
        if same:
            spread = {cols["midplane"][i] for i in same}
            secs = round(max(start_s[i] for i in same) - start_s[root])
            within = f"{secs}s" if secs < 120 else f"{round(secs / 60)} min"
            parts.append(f"same error on {len(spread)} more midplane{'s' if len(spread) > 1 else ''} "
                         f"within {within}")
        other_events = {cols["event_id"][i] for i in idx} - {cols["event_id"][root]}
        if other_events:
            parts.append(f"followed by {len(other_events)} other event type{'s' if len(other_events) > 1 else ''}")
        parts.append(scope.replace("_", "-") if not mids
                     else f"{scope.replace('_', '-')}, {len(mids)} midplane{'s' if len(mids) != 1 else ''}")
        if confidence == "high":
            parts.append(f"high confidence: {tied[0]} clearly first" if tied else "high confidence")
        elif tied:
            parts.append(f"{confidence} confidence: {len(tied)} racks tied")
        else:
            parts.append(f"{confidence} confidence: no hardware location")
        return "; ".join(parts)

    # ------------------------------------------------------------------ #
    # run
    # ------------------------------------------------------------------ #
    def run(self, logs_path: str | Path, windows_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
        t0 = time.perf_counter()
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        win = pl.read_parquet(windows_path).sort("window_start")

        clues, minutes = self.build_clues(Path(logs_path), win)
        uf, edges = self.link(clues)
        incidents, final_ids = self.build_incidents(clues, uf, edges)

        graph = {
            "nodes": [
                {"id": f"C{i}", "incident": final_ids[i], "time": clues["start"][i].isoformat(),
                 "place": clues["midplane"][i], "service": clues["service"][i],
                 "event_id": clues["event_id"][i], "lines": int(clues["lines"][i]),
                 "first_line_id": int(clues["first_line_id"][i])}
                for i in range(clues.height)
            ],
            "edges": [{"from": f"C{a}", "to": f"C{b}", "relation": r, "gap_seconds": round(g, 1)}
                      for a, b, r, g in edges],
        }
        incidents_path, graph_path, summary_path = (out / "incidents.json", out / "evidence_graph.json",
                                                    out / "correlation_summary.json")
        incidents_path.write_text(json.dumps(incidents, indent=1, default=str), encoding="utf-8")
        graph_path.write_text(json.dumps(graph, default=str), encoding="utf-8")

        # line_id -> incident_id for every ERROR+ line inside a clue (same selection as build_clues)
        lines_path = out / "incident_lines.parquet"
        every = f"{minutes}m"
        keys = clues.select("window", "midplane", "event_id").with_columns(
            pl.Series("incident_id", final_ids.tolist() if clues.height else [], dtype=pl.String))
        (pl.scan_parquet(logs_path).filter(pl.col("timestamp").is_not_null() & (pl.col("severity_rank") >= self.cfg.min_severity))
           .select("line_id", pl.col("timestamp").dt.truncate(every).alias("window"), "event_id",
                   pl.col("resource").str.extract(r"^(R\d+-M\d+)", 1).fill_null(SYSTEM).alias("midplane"))
           .join(keys.lazy(), on=["window", "midplane", "event_id"], how="inner")
           .select("line_id", "incident_id").collect().write_parquet(lines_path))

        flagged_windows = int(win.filter(pl.col("classification").is_in(["anomaly", "early_warning"])).height)
        summary = {
            "window_minutes": minutes,
            "flagged_windows": flagged_windows,
            "error_lines_in_flagged_windows": int(clues["lines"].sum()) if clues.height else 0,
            "clues": clues.height,
            "links": len(edges),
            "link_types": dict(Counter(e[2] for e in edges)),
            "incidents": len(incidents),
            "incidents_by_scope": dict(Counter(i["scope"] for i in incidents).most_common()),
            "top_root_causes": [
                {"template": t, "incidents": c} for t, c in
                Counter(i["root_cause"]["template"] for i in incidents).most_common(10)
            ],
            "top_first_locations": dict(Counter(i["first_location"] for i in incidents).most_common(10)),
            "config": asdict(self.cfg),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        if clues.height:
            summary["lines_per_incident"] = round(summary["error_lines_in_flagged_windows"] / max(len(incidents), 1), 1)
        summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

        top = sorted(incidents, key=lambda x: (x["peak_anomaly_score"], x["error_lines"]), reverse=True)
        return {
            "incidents": top[: self.cfg.max_state_incidents],
            "incidents_path": str(incidents_path),
            "evidence_graph_path": str(graph_path),
            "incident_lines_path": str(lines_path),
            "correlation_summary": summary,
        }
