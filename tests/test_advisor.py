"""Advisor agent: incident packet, on-demand calls, citation checks, fallback, recommend-only."""

import json
from pathlib import Path

import pytest

from logpulse import llm
from logpulse.advisor import agent as advisor_mod
from logpulse.advisor.agent import AdvisorAgent


@pytest.fixture()
def out_dir(tmp_path: Path) -> Path:
    inc = {
        "incident_id": "INC-00001", "start_time": "2005-11-27T15:46:10", "end_time": "2005-11-27T15:49:25",
        "duration_minutes": 3.2, "kind": "anomaly", "scope": "multi_rack", "error_lines": 40, "fatal_events": 40,
        "racks": ["R03", "R04"], "midplanes_count": 2, "nodes_count": 9, "services": ["KERNEL"],
        "explanation": "Started on R03-M1 (KERNEL FATAL, line 100)",
        "root_cause": {"line_id": 100, "time": "2005-11-27T15:46:10", "node": "R03-M1-NF-C:J07-U01", "midplane": "R03-M1",
                       "rack": "R03", "service": "KERNEL", "level": "FATAL", "event_id": "E341",
                       "template": "machine check interrupt", "message": "machine check interrupt: L2 parity error",
                       "confidence": "high", "confidence_reason": "R03 clearly first"},
        "timeline": [{"time": "2005-11-27T15:46:10", "place": "R03-M1", "node": "R03-M1-NF-C:J07-U01", "service": "KERNEL",
                      "event_id": "E341", "template": "machine check interrupt", "lines": 30, "first_line_id": 100},
                     {"time": "2005-11-27T15:46:40", "place": "R04-M0", "node": "R04-M0-N1", "service": "KERNEL",
                      "event_id": "E19", "template": "instruction address", "lines": 10, "first_line_id": 130}],
    }
    rec = {"incident_id": "INC-00001", "risk_tier": "High", "risk_score": 0.9,
           "risk_patterns": [{"pattern": "hardware fault", "because": "E341"}],
           "drivers": [{"text": "FATAL lines in the first 5 min: 40"}],
           "evidence": [{"line_id": 100, "time": "2005-11-27 15:46:10", "rack": "R03", "node": "R03-M1-NF-C:J07-U01",
                         "component": "KERNEL", "level": "FATAL", "event_id": "E341", "message": "machine check"}],
           "early_signals": {"e_fatal": 40.0, "e_racks": 2.0}}
    (tmp_path / "correlation").mkdir()
    (tmp_path / "prediction").mkdir()
    (tmp_path / "correlation/incidents.json").write_text(json.dumps([inc]))
    (tmp_path / "prediction/risk_forecast.json").write_text(json.dumps([rec]))
    return tmp_path


def test_packet_has_incident_and_no_labels(out_dir):
    p = AdvisorAgent(out_dir).packet("INC-00001")
    assert p["incident"]["incident_id"] == "INC-00001" and p["prediction"]["risk_tier"] == "High"
    assert set(p["citable_line_ids"]) == {100, 130}
    assert not advisor_mod.LABEL_KEYS & advisor_mod._all_keys(p)


def test_without_llm_returns_rule_plan(out_dir):
    r = AdvisorAgent(out_dir).recommend(AdvisorAgent(out_dir).packet("INC-00001"))   # LLM is off in tests
    assert r["source"] == "rules" and r["llm_unavailable"] == "no_key"
    assert r["actions"] and all(a["action_type"] in advisor_mod.ACTION_TYPES for a in r["actions"])
    assert r["recommend_only"] is True


def test_llm_reply_is_validated_and_never_cached(out_dir, monkeypatch):
    seen = {}

    def fake_ask_json(prompt, system, purpose, **kw):
        seen.update(kw, purpose=purpose, packet=json.loads(prompt))
        return {"summary": "s", "root_cause": {"statement": "x", "evidence_line_ids": [100, 999]},
                "actions": [{"action_type": "isolate_node_card", "action": "Isolate R03-M1", "evidence_line_ids": [100, 555],
                             "confidence": "HIGH"},
                            {"action_type": "reboot_everything", "action": "Do something", "evidence_line_ids": [130],
                             "confidence": "sure"}],
                "overall_confidence": "medium"}

    monkeypatch.setattr(llm, "ask_json", fake_ask_json)
    adv = AdvisorAgent(out_dir)
    r = adv.recommend(adv.packet("INC-00001"))
    assert seen["use_cache"] is False and seen["purpose"] == "advisor_recommend"
    assert seen["packet"]["incident"]["incident_id"] == "INC-00001"
    assert r["source"] == "llm"
    assert r["dropped_citations"] == [555, 999]                       # not in this incident -> removed
    assert r["actions"][0]["evidence_line_ids"] == [100] and r["actions"][0]["confidence"] == "high"
    assert r["actions"][1]["action_type"] == "other" and r["actions"][1]["confidence"] == "low"


def test_advisor_never_executes_anything():
    src = Path(advisor_mod.__file__).read_text(encoding="utf-8")
    assert not any(s in src for s in ("subprocess", "os.system", "Popen", "shutil.rmtree"))
