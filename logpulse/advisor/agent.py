"""
agent.py - the LogPulse advisor: actionable, evidence-cited recommendations for ONE incident, on demand.

    from logpulse.advisor.agent import AdvisorAgent
    adv = AdvisorAgent("out_full")
    packet = adv.packet("INC-00845")            # the incident as JSON (correlation + prediction, no labels)
    rec = adv.recommend(packet)                 # one fresh Cerebras call -> actions, confidence, impact, recovery
    ans = adv.ask(packet, "Why is this High?")  # follow-up question about the same incident

Design:
  - Nothing is precomputed or cached: each call happens only when the user asks, and is never written to disk.
  - The LLM gets only the incident packet. It must cite line_ids from that packet; citations are checked in code
    and anything not in the packet is removed and reported.
  - Recommend-only: it suggests steps for an operator. No code path executes an action.
  - Without an LLM key (or when the per-run cap is reached) a rule-based plan is returned, marked as such.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from logpulse import llm
from logpulse.config import load_config

ACTION_TYPES = {
    "restart_service": "restart a control or job service (MMCS, BGLMASTER, ciod, LoadLeveler)",
    "isolate_node_card": "drain / isolate the affected node card or midplane (scale-down analogue)",
    "clear_or_resubmit_jobs": "clear the job queue on the affected partition, resubmit failed jobs",
    "inspect_hardware": "run diagnostics, check or replace hardware (memory, cache, link cards, power)",
    "check_filesystem_or_network": "check I/O nodes, file system mounts, network links",
    "monitor": "watch for spread or repeats over the next windows",
    "escalate": "hand over to hardware or on-call team",
}
CONFIDENCE = ("high", "medium", "low")
LABEL_KEYS = {"is_alert", "label", "labelled_alerts", "first_window_alerts", "ground_truth_alerts", "severe"}

RECOMMEND_SYSTEM = (
    "You are the advisor agent of LogPulse, an SRE assistant for the IBM Blue Gene/L supercomputer. You receive ONE "
    "incident as JSON: the correlation agent's view (scope, racks, root cause, timeline) and the prediction agent's "
    "rating (risk tier, drivers, risk patterns, evidence log lines). Recommend what an operator should do now.\n"
    "Rules:\n"
    "- Use only facts in the JSON. Do not invent hosts, numbers or causes.\n"
    "- Every action must cite evidence_line_ids taken ONLY from citable_line_ids.\n"
    "- action_type must be one of allowed_action_types (keys).\n"
    "- You recommend; you never claim to have executed anything.\n"
    "- confidence is high / medium / low, with a short reason tied to the evidence (e.g. root-cause confidence, "
    "how many racks, whether the pattern is clear).\n"
    "Reply with ONE JSON object only:\n"
    '{"summary": str (<= 2 sentences), '
    '"root_cause": {"statement": str, "evidence_line_ids": [int]}, '
    '"actions": [{"step": int, "action_type": str, "action": str (imperative), "target": str (rack/midplane/node/'
    'service), "why": str, "evidence_line_ids": [int], "impact": str (what this step changes for users/jobs), '+
    '"expected_recovery": str (a time estimate such as "10-20 min", then what is restored), '
    '"confidence": "high|medium|low"}] (3 to MAX_ACTIONS, most urgent first), '
    '"overall_confidence": "high|medium|low", "confidence_reason": str, '
    '"impact": str (what is affected if nothing is done), "expected_recovery": str (time estimate for the whole plan), '
    '"watch_next": [str] (2-3 signals that mean it is getting worse)}'
)

ASK_SYSTEM = (
    "You are the advisor agent of LogPulse for the IBM Blue Gene/L supercomputer. Answer the operator's question "
    "about the ONE incident in the JSON, using only its facts. If the JSON cannot answer it, say so. Cite "
    "evidence_line_ids only from citable_line_ids. Recommend only; never claim to execute actions. Reply with ONE "
    'JSON object: {"answer": str (<= 6 sentences), "evidence_line_ids": [int]}'
)


def _short(s: Any, n: int) -> Any:
    return s[:n] if isinstance(s, str) else s


class AdvisorAgent:
    name = "advisor_agent"

    def __init__(self, out_dir: str | Path = "out_full", cfg: dict | None = None):
        self.out = Path(out_dir)
        self.cfg = cfg or load_config()
        self.acfg = self.cfg.get("advisor") or {}
        self._inc: dict[str, dict] | None = None
        self._rf: dict[str, dict] | None = None
        self._gauge: dict[str, str] | None = None
        self._metrics: dict | None = None

    # ------------------------------------------------------------------ data
    def _load(self) -> None:
        if self._inc is None:
            inc = json.loads((self.out / "correlation/incidents.json").read_text(encoding="utf-8"))
            self._inc = {i["incident_id"]: i for i in inc}
            rf = self.out / "prediction/risk_forecast.json"
            self._rf = {r["incident_id"]: r for r in json.loads(rf.read_text(encoding="utf-8"))} if rf.exists() else {}
            sr = self.out / "prediction/system_risk.json"
            series = json.loads(sr.read_text(encoding="utf-8")).get("series", []) if sr.exists() else []
            self._gauge = {s["time"][:13]: s["level"] for s in series}
            pm = self.out / "prediction/prediction_metrics.json"
            self._metrics = json.loads(pm.read_text(encoding="utf-8")) if pm.exists() else {}

    def incident_ids(self) -> list[str]:
        self._load()
        return list(self._inc)

    def packet(self, incident_id: str) -> dict[str, Any]:
        """Everything the advisor knows about one incident, as JSON. No labels."""
        self._load()
        inc = self._inc[incident_id]
        rec = self._rf.get(incident_id, {})
        rc = inc["root_cause"]
        n_tl = int(self.acfg.get("timeline_entries", 8))
        timeline = [{"time": t["time"][:19], "place": t["place"], "node": t.get("node"), "service": t["service"],
                     "event_id": t["event_id"], "template": _short(t["template"], 120), "lines": t["lines"],
                     "first_line_id": t["first_line_id"]} for t in inc["timeline"][:n_tl]]
        evidence = [{k: (_short(v, 200) if k == "message" else v) for k, v in e.items()} for e in rec.get("evidence", [])]
        test = (self._metrics or {}).get("evaluation", {}).get("test", {}).get("tiers", {})
        reliability = {t: f"{v['precision']:.0%} of {t} ratings were really severe on the test period"
                       for t, v in test.items() if v.get("precision") is not None}
        pkt = {
            "incident": {
                "incident_id": incident_id, "start": inc["start_time"][:19], "end": inc["end_time"][:19],
                "duration_minutes": round(inc["duration_minutes"], 1), "scope": inc["scope"], "kind": inc["kind"],
                "racks_affected": len(inc["racks"]), "racks": inc["racks"][:12], "midplanes_affected": inc["midplanes_count"],
                "nodes_affected": inc["nodes_count"], "services": inc["services"], "error_lines": inc["error_lines"],
                "fatal_lines": inc["fatal_events"], "explanation": inc["explanation"],
            },
            "root_cause": {"line_id": rc["line_id"], "time": rc["time"][:19], "node": rc.get("node"),
                           "midplane": rc.get("midplane"), "rack": rc.get("rack"), "service": rc["service"],
                           "level": rc["level"], "event_id": rc["event_id"], "template": _short(rc["template"], 160),
                           "message": _short(rc["message"], 200), "confidence": rc["confidence"],
                           "confidence_reason": rc.get("confidence_reason")},
            "timeline_first_message_types": timeline,
            "prediction": {
                "risk_tier": rec.get("risk_tier"), "risk_score": rec.get("risk_score"),
                "tier_meaning": {"High": "act now", "Medium": "watch", "Low": "low priority"}.get(rec.get("risk_tier")),
                "tier_reliability": reliability.get("High" if rec.get("risk_tier") == "High" else "High+Medium"),
                "risk_patterns": rec.get("risk_patterns", []),
                "drivers": [d["text"] for d in rec.get("drivers", [])],
                "first_5_minutes": rec.get("early_signals", {}),
            },
            "evidence_lines": evidence,
            "system_risk_at_start": (self._gauge or {}).get(inc["start_time"][:13].replace("T", " ")),
            "allowed_action_types": ACTION_TYPES,
        }
        pkt["citable_line_ids"] = sorted({rc["line_id"], *(e["line_id"] for e in evidence),
                                          *(t["first_line_id"] for t in timeline)})
        assert not LABEL_KEYS & _all_keys(pkt), "label field in advisor packet"
        return pkt

    # ------------------------------------------------------------------ recommendations
    def recommend(self, packet: dict[str, Any]) -> dict[str, Any]:
        """One fresh LLM call (no cache). Falls back to rules if the LLM is unavailable."""
        started = datetime.now()
        max_actions = int(self.acfg.get("max_actions", 6))
        system = RECOMMEND_SYSTEM.replace("MAX_ACTIONS", str(max_actions))
        reply = llm.ask_json(json.dumps(packet, default=str), system, purpose="advisor_recommend", cfg=self.cfg,
                             max_tokens=int(self.acfg.get("max_tokens", 3000)), use_cache=False)
        if isinstance(reply, dict) and reply.get("actions"):
            out = self._validate(reply, packet, max_actions)
            out["source"] = "llm"
        else:
            out = self.rule_plan(packet)
            out["source"] = "rules"
            out["llm_unavailable"] = llm.LAST_ERROR.get("advisor_recommend") or "bad reply"
        out["incident_id"] = packet["incident"]["incident_id"]
        out["generated_at"] = started.isoformat(timespec="seconds")
        out["seconds"] = round((datetime.now() - started).total_seconds(), 1)
        out["recommend_only"] = True
        return out

    def ask(self, packet: dict[str, Any], question: str, history: list[dict[str, str]] | None = None) -> dict[str, Any]:
        """Follow-up question about the same incident (fresh call, no cache)."""
        prompt = json.dumps({"incident_json": packet, "previous_turns": (history or [])[-4:], "question": question},
                            default=str)
        reply = llm.ask_json(prompt, ASK_SYSTEM, purpose="advisor_followup", cfg=self.cfg, max_tokens=1500,
                             use_cache=False)
        if not isinstance(reply, dict) or not reply.get("answer"):
            why = llm.LAST_ERROR.get("advisor_followup") or "bad reply"
            return {"answer": f"The LLM is not available ({why}). The incident facts are in the JSON above.",
                    "evidence_line_ids": [], "source": "none"}
        ok, bad = _check_ids(reply.get("evidence_line_ids"), packet)
        return {"answer": str(reply["answer"]), "evidence_line_ids": ok, "dropped_citations": bad, "source": "llm"}

    # ------------------------------------------------------------------ checks and fallback
    def _validate(self, r: dict[str, Any], packet: dict[str, Any], max_actions: int) -> dict[str, Any]:
        dropped: list[int] = []
        actions = []
        for i, a in enumerate((r.get("actions") or [])[:max_actions], 1):
            if not isinstance(a, dict) or not a.get("action"):
                continue
            ok, bad = _check_ids(a.get("evidence_line_ids"), packet)
            dropped += bad
            atype = a.get("action_type") if a.get("action_type") in ACTION_TYPES else "other"
            conf = str(a.get("confidence", "")).lower()
            actions.append({"step": i, "action_type": atype, "action": str(a["action"]), "target": a.get("target"),
                            "why": a.get("why"), "evidence_line_ids": ok, "impact": a.get("impact"),
                            "expected_recovery": a.get("expected_recovery"),
                            "confidence": conf if conf in CONFIDENCE else "low"})
        rc = r.get("root_cause") if isinstance(r.get("root_cause"), dict) else {}
        rc_ok, rc_bad = _check_ids(rc.get("evidence_line_ids"), packet)
        dropped += rc_bad
        oc = str(r.get("overall_confidence", "")).lower()
        return {"summary": r.get("summary"),
                "root_cause": {"statement": rc.get("statement"), "evidence_line_ids": rc_ok},
                "actions": actions, "overall_confidence": oc if oc in CONFIDENCE else "low",
                "confidence_reason": r.get("confidence_reason"), "impact": r.get("impact"),
                "expected_recovery": r.get("expected_recovery"), "watch_next": r.get("watch_next") or [],
                "dropped_citations": sorted(set(dropped))}

    def rule_plan(self, packet: dict[str, Any]) -> dict[str, Any]:
        """Deterministic plan from the risk pattern and root cause (used when no LLM is available)."""
        inc, rc, pred = packet["incident"], packet["root_cause"], packet["prediction"]
        where = rc.get("node") or rc.get("midplane") or rc.get("rack") or rc["service"]
        pats = [p["pattern"] for p in pred.get("risk_patterns") or []]
        ev = [rc["line_id"]]
        steps: list[tuple[str, str, str]] = []
        if rc["service"] in ("MMCS", "BGLMASTER", "CMCS", "APP") or "restart churn" in pats:
            steps.append(("restart_service", f"Restart the {rc['service']} service handling {where} after saving its logs",
                          "control or job service errors start the incident"))
        if "hardware fault" in pats or rc["service"] in ("KERNEL", "HARDWARE", "LINKCARD"):
            steps.append(("isolate_node_card", f"Drain and isolate {rc.get('midplane') or where} from new jobs",
                          "hardware-level errors; keep new jobs off the faulty part"))
            steps.append(("inspect_hardware", f"Run diagnostics on {where} ({rc['event_id']}: {rc['template'][:60]})",
                          "confirm the failing component before returning it to service"))
        if inc["racks_affected"] > 1 or inc["scope"] in ("multi_rack", "system_wide"):
            steps.append(("clear_or_resubmit_jobs", f"Check and resubmit jobs on the {inc['racks_affected']} affected racks",
                          "errors spread across racks; running jobs are likely lost"))
        steps.append(("monitor", f"Watch for {rc['event_id']} on new racks in the next 15 minutes",
                      "spread means the fault is not contained"))
        if pred.get("risk_tier") == "High":
            steps.append(("escalate", "Escalate to the on-call hardware team", "rated High: act now"))
        conf = {"high": "medium", "medium": "medium", "low": "low"}.get(rc["confidence"], "low")
        return {"summary": inc["explanation"],
                "root_cause": {"statement": f"{rc['service']} {rc['level']} {rc['event_id']} on {where}: "
                                            f"{rc['message'][:120]}", "evidence_line_ids": ev},
                "actions": [{"step": i, "action_type": t, "action": a, "target": where, "why": w,
                             "evidence_line_ids": ev, "impact": None, "expected_recovery": None, "confidence": conf}
                            for i, (t, a, w) in enumerate(steps[: int(self.acfg.get("max_actions", 6))], 1)],
                "overall_confidence": conf,
                "confidence_reason": f"rule-based plan; root-cause confidence {rc['confidence']}",
                "impact": f"{inc['nodes_affected']} nodes on {inc['racks_affected']} racks ({inc['scope']})",
                "expected_recovery": None, "watch_next": [], "dropped_citations": []}


def _check_ids(ids: Any, packet: dict[str, Any]) -> tuple[list[int], list[int]]:
    allowed = set(packet["citable_line_ids"])
    ok, bad = [], []
    for x in ids or []:
        try:
            v = int(x)
        except (TypeError, ValueError):
            continue
        (ok if v in allowed else bad).append(v)
    return ok, bad


def _all_keys(obj: Any) -> set[str]:
    if isinstance(obj, dict):
        return set(obj) | {k for v in obj.values() for k in _all_keys(v)}
    if isinstance(obj, list):
        return {k for v in obj for k in _all_keys(v)}
    return set()
