"""
patterns.py - name the risk pattern of an incident and pick its evidence lines (first 5 minutes only).

Patterns (brief: "identify risk patterns"), in priority order; every pattern that fires is listed, the first is primary:

    hardware fault                hardware component, or a hardware message (parity, ECC, power, machine check, ...)
    increasing latency (proxy)    >= min_lines timeout / retry lines in the first 5 min
    resource saturation (proxy)   >= min_lines corrected memory / cache errors in the first 5 min
    restart churn                 >= min_lines restart / reboot / shutdown lines in the first 5 min
    error spike                   >= error_spike_fatal FATAL lines, or error z-score >= error_spike_z
    mixed / low signal            none of the above

"Proxy" because BGL logs have no latency or utilisation metrics: the pattern is read from log messages.
The correlation agent's root cause is chosen over the whole incident, so here it is used only if it was already
visible in the first 5 minutes; otherwise the incident's first error stands in.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any

HARDWARE_COMPONENTS = {"HARDWARE", "LINKCARD", "DISCOVERY"}
HARDWARE_RX = re.compile(r"parity|ecc|machine check|power module|power supply|temperature|fan|voltage|"
                         r"link card|linkcard|ddr|sram|dcache|icache|torus|nodecard", re.I)


def cutoff(inc: dict[str, Any], window_minutes: int) -> datetime:
    return datetime.fromisoformat(inc["start_time"]) + timedelta(minutes=window_minutes)


def first_window_timeline(inc: dict[str, Any], window_minutes: int) -> list[dict[str, Any]]:
    cut = cutoff(inc, window_minutes)
    return [t for t in (inc.get("timeline") or []) if datetime.fromisoformat(t["time"]) < cut]


def early_root(inc: dict[str, Any], window_minutes: int) -> dict[str, Any]:
    """Root cause if already visible at rating time, else the first error (as a root-cause-shaped dict)."""
    rc = inc["root_cause"]
    if datetime.fromisoformat(rc["time"]) < cutoff(inc, window_minutes):
        return rc | {"visible_at_rating": True}
    t = (inc.get("timeline") or [{}])[0]
    return {"line_id": t.get("first_line_id"), "time": t.get("time"), "node": t.get("node"), "midplane": t.get("place"),
            "rack": (t.get("place") or "")[:3] if (t.get("place") or "").startswith("R") else None,
            "service": t.get("service"), "level": None, "event_id": t.get("event_id"), "template": t.get("template"),
            "message": t.get("template"), "visible_at_rating": False}


def risk_patterns(row: dict[str, Any], inc: dict[str, Any], pc: dict[str, Any], window_minutes: int = 5) -> list[dict[str, str]]:
    """Only first-window facts (no look-ahead)."""
    early = first_window_timeline(inc, window_minutes)
    services = {t.get("service") for t in early}
    text = " ".join(f"{t.get('template') or ''}" for t in early[:5])
    rc = early_root(inc, window_minutes)
    text += f" {rc.get('message') or ''}"
    n = pc["min_lines"]
    out = []
    if services & HARDWARE_COMPONENTS or HARDWARE_RX.search(text):
        hw = next((t for t in early if t.get("service") in HARDWARE_COMPONENTS or HARDWARE_RX.search(t.get("template") or "")),
                  early[0] if early else {})
        out.append({"pattern": "hardware fault",
                    "because": f"{hw.get('service')} {hw.get('event_id')}: {(hw.get('template') or '')[:90]}"})
    if row["p_timeout_retry"] >= n:
        out.append({"pattern": "increasing latency (proxy)",
                    "because": f"{row['p_timeout_retry']:g} timeout / retry lines in the first 5 min"})
    if row["p_corrected"] >= n:
        out.append({"pattern": "resource saturation (proxy)",
                    "because": f"{row['p_corrected']:g} corrected memory / cache errors in the first 5 min"})
    if row["p_restart"] >= n:
        out.append({"pattern": "restart churn", "because": f"{row['p_restart']:g} restart / reboot lines in the first 5 min"})
    if row["e_fatal"] >= pc["error_spike_fatal"] or row["w_error_z"] >= pc["error_spike_z"]:
        out.append({"pattern": "error spike",
                    "because": f"{row['e_fatal']:g} FATAL lines, error z-score {row['w_error_z']:.1f} in the first 5 min"})
    return out or [{"pattern": "mixed / low signal", "because": "no single strong signal in the first 5 min"}]


def evidence_ids(inc: dict[str, Any], window_minutes: int, limit: int) -> list[int]:
    """First error, root cause (if visible by then) and first line of each early clue, in time order."""
    cut = cutoff(inc, window_minutes)
    rc = inc["root_cause"]
    cands = [(t["time"], t["first_line_id"]) for t in (inc.get("timeline") or [])]
    cands.append((rc["time"], rc["line_id"]))
    out: list[int] = []
    for ts, lid in sorted(cands, key=lambda x: (x[0], x[1] or 0)):
        if lid is not None and lid not in out and datetime.fromisoformat(ts) < cut:
            out.append(int(lid))
    return out[:limit]
