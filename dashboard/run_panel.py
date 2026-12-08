"""run_panel.py - launch the full pipeline from the dashboard and show each stage's output as it completes.

The pipeline runs as a background process (python run_pipeline.py ...) writing to <out>/dashboard_run.log, so it keeps
running while the page reruns. A fragment polls the log every 2 s; a stage counts as done when its completion line
appears (or a later stage starts), and its output is read from the files it wrote AFTER the run started (no stale
results from earlier runs).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

# stage -> (log prefix, text on its completion line)
STAGES = [
    ("1 · Parser", "[parser]", "Done"),
    ("2 · Anomaly + W1", "[anomaly]", "anomaly events"),
    ("3 · Correlation", "[correlation]", "incidents"),
    ("4 · Prediction", "[prediction]", "tiers"),
]


@st.cache_resource
def _runs() -> dict:
    """Server-wide registry of launched runs (survives page reruns)."""
    return {}


def _fresh_json(out: Path, rel: str, since: float):
    f = out / rel
    if f.exists() and f.stat().st_mtime >= since:
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except ValueError:      # still being written
            return None
    return None


def _stage_done(i: int, text: str, finished_ok: bool) -> bool:
    prefix, marker = STAGES[i][1], STAGES[i][2]
    return finished_ok or any(ln.startswith(prefix) and marker in ln for ln in text.splitlines())


def _render_output(i: int, out: Path, since: float) -> None:
    import pandas as pd
    if i == 0:
        ps = _fresh_json(out, "parse_summary.json", since)
        if ps:
            c = st.columns(4)
            c[0].metric("Lines parsed", f"{ps['lines_parsed']:,}")
            c[1].metric("Malformed", f"{ps['lines_malformed']:,}")
            c[2].metric("Templates", f"{ps['templates']:,}")
            c[3].metric("Parse time", f"{ps.get('parse_seconds', 0):.0f} s")
            st.caption(f"Time range {ps['time_range'][0][:16]} → {ps['time_range'][1][:16]} · "
                       f"{ps.get('nodes', 0):,} nodes · {ps.get('racks', 0)} racks")
    elif i == 1:
        a = _fresh_json(out, "anomaly/anomaly_summary.json", since)
        f = _fresh_json(out, "anomaly/foundation_summary.json", since) or {}
        if a:
            vm = a.get("validation_metrics", {})
            c = st.columns(5)
            c[0].metric("Windows", f"{a['total_windows']:,}")
            c[1].metric("Anomaly", f"{a['anomaly_windows']:,}")
            c[2].metric("Early warning", f"{a['early_warning_windows']:,}")
            c[3].metric("Alert windows flagged", f"{vm.get('window_recall', 0):.1%}" if vm else "–")
            c[4].metric("Rack/midplane events", f"{f.get('anomaly_events', 0):,}")
    elif i == 2:
        cs = _fresh_json(out, "correlation/correlation_summary.json", since)
        if cs:
            c = st.columns(4)
            c[0].metric("Error lines", f"{cs['error_lines_in_flagged_windows']:,}")
            c[1].metric("Clues", f"{cs['clues']:,}")
            c[2].metric("Links", f"{cs['links']:,}")
            c[3].metric("Incidents", f"{cs['incidents']:,}")
            st.caption("Scope: " + ", ".join(f"{k} {v}" for k, v in cs["incidents_by_scope"].items()))
    elif i == 3:
        pm = _fresh_json(out, "prediction/prediction_metrics.json", since)
        if pm:
            t = pm.get("evaluation", {}).get("test", {})
            h = t.get("tiers", {}).get("High", {})
            c = st.columns(5)
            c[0].metric("Model", pm["chosen_model"]["family"].replace("_", " "))
            c[1].metric("Test AUC", f"{t.get('auc')}" if t else "–")
            c[2].metric("High precision", f"{h.get('precision', 0):.1%}" if h.get("precision") is not None else "–")
            c[3].metric("High false alarms", f"{h.get('false_alarms', '–')}")
            c[4].metric("Tiers H/M/L", "/".join(str(pm["tier_counts"][k]) for k in ("High", "Medium", "Low")))
            st.dataframe(pd.DataFrame([{"tier": k, "incidents": v} for k, v in pm["tier_counts"].items()]),
                         hide_index=True)


def run_panel(view_out_key: str) -> None:
    runs = _runs()
    st.subheader("Run the full pipeline")
    st.caption("Runs parser → anomaly + W1 → correlation → prediction on the full BGL log in the background "
               "(about 4–5 minutes). Each stage shows its results as soon as it finishes.")
    c1, c2, c3 = st.columns([2, 1, 1])
    log_path = c1.text_input("Log file", value="data/BGL.log", key="run-log")
    run_out = c2.text_input("Output folder", value="out_run", key="run-out")
    llm_on = c3.checkbox("LLM notes (cached)", value=True, key="run-llm",
                         help="Prediction notes come from the LLM cache (no new cost for unchanged incidents). "
                              "Untick to switch the LLM off for this run.")
    cur = runs.get(run_out)
    running = cur is not None and cur["proc"].poll() is None
    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("Run pipeline", type="primary", disabled=running, key="run-go"):
        if not (ROOT / log_path).exists():
            st.error(f"`{log_path}` not found. Download BGL.log from Zenodo into data/.")
        elif run_out.strip() in ("out_full", ""):
            st.error("Pick another output folder so the current results are not overwritten while you view them.")
        else:
            out = ROOT / run_out
            out.mkdir(parents=True, exist_ok=True)
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1"}
            if not llm_on:
                env["LLM_PROVIDER"] = "none"
            logf = open(out / "dashboard_run.log", "w", encoding="utf-8")   # noqa: SIM115 (kept open for the child)
            proc = subprocess.Popen([sys.executable, "run_pipeline.py", "--log", log_path, "--out", run_out],
                                    cwd=ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT)
            runs[run_out] = {"proc": proc, "start": time.time(), "log": out / "dashboard_run.log", "logf": logf,
                             "stage_times": {}}
            st.rerun()
    if b2.button("Stop", disabled=not running, key="run-stop"):
        cur["proc"].terminate()
        st.rerun()
    if run_out in runs:
        _progress(run_out, view_out_key)


@st.fragment(run_every="2s")
def _progress(run_out: str, view_out_key: str) -> None:
    run = _runs().get(run_out)
    if not run:
        return
    rc = run["proc"].poll()
    text = run["log"].read_text(encoding="utf-8", errors="replace") if run["log"].exists() else ""
    elapsed = time.time() - run["start"]
    ok = rc == 0
    if rc is None:
        st.info(f"Running … {elapsed / 60:.1f} min elapsed")
    elif ok:
        st.success(f"Finished in {elapsed / 60:.1f} min.")
    else:
        st.error(f"Stopped or failed (exit code {rc}). See the log below.")
    out = ROOT / run_out
    prev_done = True
    for i, (name, _, _) in enumerate(STAGES):
        done = _stage_done(i, text, ok)
        started = done or prev_done
        prev_done = done
        if done and i not in run["stage_times"]:
            run["stage_times"][i] = elapsed
        if done:
            prev = max([0.0] + [t for j, t in run["stage_times"].items() if j < i])
            took = run["stage_times"][i] - prev
            with st.status(f"{name} — done ({took:.0f} s)", state="complete", expanded=True):
                _render_output(i, out, run["start"])
        elif started and rc is None:
            st.status(f"{name} — running …", state="running", expanded=False)
        elif started:
            st.status(f"{name} — did not finish", state="error", expanded=False)
        else:
            st.markdown(f"<span style='color:#666666'>○ {name} — waiting</span>", unsafe_allow_html=True)
    with st.expander("Live log"):
        st.code("\n".join(text.splitlines()[-40:]) or "(no output yet)", language=None)
    if ok:
        def _view():
            st.session_state[view_out_key] = run_out
        if st.button(f"View this run in all tabs ({run_out})", on_click=_view, key="run-view"):
            st.rerun(scope="app")
