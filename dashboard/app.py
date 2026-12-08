"""
app.py - LogPulse dashboard: the pipeline from data load to prediction, with each agent's results.

    streamlit run dashboard/app.py                 # reads out_full/

It only reads the files the pipeline wrote. Labels appear only in evaluation panels, never as model inputs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard import data as D  # noqa: E402

# ---- palette (dataviz reference palette, light mode) ------------------------------------------------------- #
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TIER_COLORS = {"High": "#dc3c3d", "Medium": "#fbb315", "Low": "#0aac23"}       # status colours, always labelled
TIER_ORDER = ["High", "Medium", "Low"]
INK2, GRID = "#666666", "#e7e7e7"

st.set_page_config(page_title="LogPulse dashboard", layout="wide")


def theme():
    return {"config": {"view": {"stroke": None}, "axis": {"labelColor": INK2, "titleColor": INK2, "gridColor": GRID,
                                                          "domainColor": "#c2c2c2", "tickColor": "#c2c2c2"},
                       "legend": {"labelColor": INK2, "titleColor": INK2, "orient": "top"},
                       "range": {"category": SERIES}, "font": "system-ui, -apple-system, 'Segoe UI', sans-serif"}}


alt.theme.register("logpulse", enable=True)(theme)


def pct(x, d=1):
    return "–" if x is None or pd.isna(x) else f"{x * 100:.{d}f}%"


def num(x, d=0):
    return "–" if x is None or pd.isna(x) else f"{x:,.{d}f}"


def hbar(df: pd.DataFrame, cat: str, val: str, title: str = "", color: str = SERIES[0], fmt: str = ",.0f",
         height: int | None = None, sort="-x"):
    """One-series horizontal bar chart with hover tooltip (no legend: the title names the series)."""
    h = height or max(120, 26 * len(df))
    return (alt.Chart(df, title=title, height=h)
            .mark_bar(color=color, cornerRadiusEnd=4, size=16)
            .encode(y=alt.Y(f"{cat}:N", sort=sort, title=None, axis=alt.Axis(labelLimit=320)),
                    x=alt.X(f"{val}:Q", title=None, axis=alt.Axis(format=fmt, grid=True)),
                    tooltip=[alt.Tooltip(f"{cat}:N"), alt.Tooltip(f"{val}:Q", format=fmt)]))


def tier_bar(counts: dict, title: str):
    df = pd.DataFrame({"tier": list(counts), "incidents": list(counts.values())})
    return (alt.Chart(df, title=title, height=110)
            .mark_bar(cornerRadiusEnd=4, size=18)
            .encode(y=alt.Y("tier:N", sort=TIER_ORDER, title=None),
                    x=alt.X("incidents:Q", title=None),
                    color=alt.Color("tier:N", scale=alt.Scale(domain=TIER_ORDER,
                                                              range=[TIER_COLORS[t] for t in TIER_ORDER]), legend=None),
                    tooltip=["tier", "incidents"]))


# ---- sidebar: which run to show -------------------------------------------------------------------------- #
from dashboard.run_panel import run_panel  # noqa: E402

st.session_state.setdefault("view_out", "out_full")
with st.sidebar:
    st.header("LogPulse")
    out = st.text_input("Pipeline output folder", key="view_out")
    st.caption("Results are read from the files the pipeline wrote in this folder. The **Run pipeline** tab runs "
               "the full log and can switch this folder to the new run.")

needed = ["parse_summary.json", "anomaly/anomaly_summary.json", "correlation/correlation_summary.json",
          "prediction/prediction_metrics.json"]
missing = [n for n in needed if not D.has(out, n)]
if missing:
    st.error(f"`{out}` is missing {', '.join(missing)}. Run the pipeline below, or pick another folder.")
    run_panel("view_out")
    st.stop()

ps = D.jload(out, "parse_summary.json")
asum = D.jload(out, "anomaly/anomaly_summary.json")
fsum = D.jload(out, "anomaly/foundation_summary.json") if D.has(out, "anomaly/foundation_summary.json") else {}
cs = D.jload(out, "correlation/correlation_summary.json")
pm = D.jload(out, "prediction/prediction_metrics.json")
sp = D.splits(out)
ev = pm["evaluation"]
test = ev.get("test", {})
th = test.get("tiers", {}).get("High", {})
thm = test.get("tiers", {}).get("High+Medium", {})

st.title("LogPulse: from raw logs to risk ratings")
st.caption(f"Blue Gene/L (BGL) supercomputer logs · output folder `{out}` · "
           f"{ps['time_range'][0][:10]} to {ps['time_range'][1][:10]}")

tabs = st.tabs(["Overview", "1 · Data load & parser", "2 · Anomaly + W1", "3 · Correlation", "4 · Prediction",
                "5 · Advisor", "Scenarios & limits", "▶ Run pipeline"])

with tabs[7]:
    run_panel("view_out")


# ---- advisor panel (on demand: one fresh LLM call per click, nothing precomputed or cached) ------------------- #
@st.cache_resource(show_spinner=False)
def advisor_for(out_dir: str):
    from logpulse.advisor.agent import AdvisorAgent
    return AdvisorAgent(out_dir)


def advisor_panel(incident_id: str, key: str) -> None:
    from logpulse import llm
    adv = advisor_for(out)
    packet = adv.packet(incident_id)
    advice = st.session_state.setdefault("advice", {})
    chat = st.session_state.setdefault("advisor_chat", {})
    caps = adv.cfg["llm"].get("caps", {})
    left = caps.get("advisor_recommend", 0) - llm.used("advisor_recommend")
    st.markdown(f"#### Advisor agent · {incident_id}")
    st.caption("Sends this incident as JSON to the Cerebras LLM **only when you click**, asks for actionable "
               "recommendations, and checks every cited log line against the incident. Recommend-only: nothing is "
               f"executed. Calls left this server run: {max(left, 0)}.")
    with st.expander("Incident JSON sent to the advisor"):
        st.json(packet, expanded=False)
    label = "Regenerate recommendations" if incident_id in advice else "Get actionable recommendations"
    if st.button(label, key=f"{key}-rec", type="primary"):
        with st.spinner("Asking the advisor (Cerebras) ..."):
            advice[incident_id] = adv.recommend(packet)
        st.rerun()
    r = advice.get(incident_id)
    if r:
        lines = {e["line_id"]: e for e in packet["evidence_lines"]}
        lines.setdefault(packet["root_cause"]["line_id"], {"line_id": packet["root_cause"]["line_id"],
                                                          "time": packet["root_cause"]["time"],
                                                          "node": packet["root_cause"]["node"],
                                                          "message": packet["root_cause"]["message"]})
        for t in packet["timeline_first_message_types"]:
            lines.setdefault(t["first_line_id"], {"line_id": t["first_line_id"], "time": t["time"], "node": t["node"],
                                                  "message": t["template"]})
        src = {"llm": "LLM (Cerebras, fresh call)", "rules": "rule-based fallback"}[r["source"]]
        st.markdown(f"**Source:** {src} · generated {r['generated_at']} in {r['seconds']} s · "
                    f"overall confidence **{r['overall_confidence']}**")
        if r["source"] == "rules":
            st.warning(f"LLM not used ({r.get('llm_unavailable')}); showing the rule-based plan.")
        st.markdown(f"**Summary:** {r.get('summary') or ''}")
        rc = r.get("root_cause") or {}
        st.markdown(f"**Root cause:** {rc.get('statement') or ''} "
                    f"(lines {', '.join(map(str, rc.get('evidence_line_ids') or [])) or '–'})")
        st.dataframe(pd.DataFrame([{
            "step": a["step"], "type": a["action_type"], "action": a["action"], "target": a.get("target"),
            "why": a.get("why"), "evidence lines": ", ".join(map(str, a["evidence_line_ids"])),
            "impact": a.get("impact"), "expected recovery": a.get("expected_recovery"),
            "confidence": a["confidence"]} for a in r["actions"]]), hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        c1.markdown(f"**If nothing is done:** {r.get('impact') or '–'}  \n"
                    f"**Expected recovery:** {r.get('expected_recovery') or '–'}  \n"
                    f"**Confidence reason:** {r.get('confidence_reason') or '–'}")
        if r.get("watch_next"):
            c2.markdown("**Watch next:**  \n" + "\n".join(f"- {w}" for w in r["watch_next"]))
        if r.get("dropped_citations"):
            st.warning(f"Removed citations not in this incident: {r['dropped_citations']}")
        cited = sorted({i for a in r["actions"] for i in a["evidence_line_ids"]} | set(rc.get("evidence_line_ids") or []))
        if cited:
            st.markdown("**Cited log lines**")
            st.dataframe(pd.DataFrame([lines[i] for i in cited if i in lines]), hide_index=True, width="stretch")

    st.markdown("**Ask about this incident**")
    turns = chat.setdefault(incident_id, [])
    for t in turns:
        st.chat_message("user").write(t["q"])
        st.chat_message("assistant").write(t["a"] + (f"  \n_lines: {', '.join(map(str, t['ids']))}_" if t["ids"] else ""))
    with st.form(f"{key}-ask", clear_on_submit=True):
        q = st.text_input("Question", placeholder="e.g. Why is this High? What should I check first on R03?")
        if st.form_submit_button("Ask the advisor") and q.strip():
            with st.spinner("Asking the advisor ..."):
                ans = adv.ask(packet, q.strip(), [{"question": t["q"], "answer": t["a"]} for t in turns])
            turns.append({"q": q.strip(), "a": ans["answer"], "ids": ans.get("evidence_line_ids", [])})
            st.rerun()

# =========================================================================================================== #
# Overview
# =========================================================================================================== #
with tabs[0]:
    st.subheader("The pipeline")
    st.graphviz_chart("""
digraph G {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#f9f9f9", color="#c2c2c2", fontname="Segoe UI", fontsize=11];
  edge [color="#666666", fontname="Segoe UI", fontsize=9, fontcolor="#666666"];
  log [label="raw BGL.log\\n4.7M lines", shape=cylinder, fillcolor="#ffffff"];
  p [label="1. Parser agent\\nheader split · Drain3 templates\\nbursts · quarantine"];
  a [label="2. Anomaly agent + W1\\n5-min windows · robust z-scores\\nsplits · rack/midplane anomalies"];
  c [label="3. Correlation agent\\nclues → links → incidents\\nroot cause + confidence"];
  r [label="4. Prediction agent\\nfirst-5-min features → GBM\\nHigh / Medium / Low + evidence"];
  llm [label="LLM operator notes\\n(top 5 High, cached)", fillcolor="#ffffff", style="rounded,dashed"];
  g [label="System risk gauge\\n(hourly, context only)", fillcolor="#ffffff", style="rounded,dashed"];
  adv [label="5. Advisor agent\\nincident JSON → Cerebras (on demand)\\nactions · confidence · impact · recovery"];
  log -> p; p -> a [label="bgl_structured.parquet"]; a -> c [label="windows + parsed logs\\nsplits.json"];
  c -> r [label="incidents.json\\nincident_lines.parquet"]; r -> llm; r -> g; c -> adv [label="incident"]; r -> adv [label="rating + evidence"];
}""", width="stretch")

    st.subheader("Headline results (full timeline unless stated)")
    c1, c2, c3, c4 = st.columns(4)
    vm = asum.get("validation_metrics", {})
    c1.metric("1 · Lines parsed", num(ps["lines_parsed"]), f"{num(ps['templates'])} templates", delta_color="off")
    c2.metric("2 · Alert windows flagged", pct(vm.get("window_recall")),
              f"{num(asum['anomaly_windows'] + asum['early_warning_windows'])} flagged windows", delta_color="off")
    c3.metric("3 · Incidents", num(cs["incidents"]), f"from {num(cs['error_lines_in_flagged_windows'])} error lines",
              delta_color="off")
    c4.metric("4 · Test AUC (severity triage)", num(test.get("auc"), 2),
              f"High precision {pct(th.get('precision'))}", delta_color="off")

    st.subheader("Time splits (no look-ahead)")
    st.caption("Everything is chosen on train + val. Test is scored once; the holdout (last part of test) is the "
               "final check. A 60-minute purge gap separates the splits.")
    st.dataframe(pd.DataFrame([
        {"split": k, "from": sp[k][0][:16].replace("T", " "), "to": sp[k][1][:16].replace("T", " "),
         "used for": {"train": "baselines, rarity, model training",
                      "val": "model selection (with train, time-ordered CV)",
                      "test": "scored once", "holdout": "final honest check (last part of test)"}[k]}
        for k in ("train", "val", "test", "holdout")]), hide_index=True, width="stretch")
    st.info("Labels (BGL alert flags) are never a model input. They are used only to define the prediction target "
            "and to score results. A test removes every test-period label and checks that no prediction changes.")

# =========================================================================================================== #
# 1. Parser
# =========================================================================================================== #
with tabs[1]:
    st.subheader("Data load: raw lines in")
    raw = D.raw_lines(ps.get("log_file", ""))
    if raw:
        st.code("\n".join(raw), language=None)
    else:
        st.caption(f"Raw log `{ps.get('log_file')}` not found here; showing the parsed result only.")

    c = st.columns(5)
    c[0].metric("Lines read", num(ps["lines_read"]))
    c[1].metric("Parsed", num(ps["lines_parsed"]))
    c[2].metric("Malformed (quarantined)", num(ps["lines_malformed"]))
    c[3].metric("Templates (Drain3)", num(ps["templates"]))
    c[4].metric("Parse time", f"{ps.get('parse_seconds', 0):.0f} s")
    c = st.columns(5)
    c[0].metric("Nodes", num(ps.get("nodes")))
    c[1].metric("Racks", num(ps.get("racks")))
    acc = ps.get("evaluation_only", {}).get("parser_grouping_accuracy")
    c[2].metric("Template accuracy", pct(acc, 2) if acc is not None else "98.15%",
                "vs Loghub ground truth" + ("" if acc is not None else " (2k sample)"), delta_color="off")
    c[3].metric("Mode", ps.get("mode", "–"))
    c[4].metric("Unseen template lines", num(ps.get("unseen_template_lines")))

    st.subheader("Structured output: one typed row per line")
    st.dataframe(D.parsed_sample(out), hide_index=True, width="stretch", height=260)

    l, r = st.columns(2)
    lv = pd.DataFrame(list(ps["levels"].items()), columns=["level", "lines"])
    l.altair_chart(hbar(lv, "level", "lines", "Lines by level"), width="stretch")
    comp = pd.DataFrame(list(ps["components"].items()), columns=["component", "lines"])
    r.altair_chart(hbar(comp, "component", "lines", "Lines by component"), width="stretch")

    st.subheader("Most common templates")
    st.dataframe(pd.DataFrame(ps["top_templates"]), hide_index=True, width="stretch")

    eo = ps.get("evaluation_only", {})
    if eo:
        st.subheader("Labels (kept apart, for evaluation only)")
        c = st.columns(4)
        c[0].metric("Labelled alert lines", num(eo.get("alert_lines")), pct(eo.get("alert_rate")), delta_color="off")
        c[1].metric("FATAL lines", num(eo.get("fatal_lines")))
        c[2].metric("FATAL lines labelled normal", num(eo.get("fatal_labelled_normal")),
                    pct(eo["fatal_labelled_normal"] / max(eo["fatal_lines"], 1)), delta_color="off")
        c[3].metric("Templates always / mixed / never alert",
                    f"{eo.get('templates_always_alert')} / {eo.get('templates_mixed')} / {eo.get('templates_never_alert')}")
        st.caption("More than half of FATAL lines are labelled normal, so severity alone is not an anomaly signal.")

# =========================================================================================================== #
# 2. Anomaly + W1
# =========================================================================================================== #
with tabs[2]:
    st.subheader("Anomaly agent: which 5-minute windows look wrong?")
    st.caption("Robust z-scores (rolling median / MAD, baselines from train only) on error count, error rate, rare "
               "messages and volume. Each window is classed anomaly, early_warning, benign volume spike, or normal.")
    vm = asum.get("validation_metrics", {})
    c = st.columns(5)
    c[0].metric("Windows", num(asum["total_windows"]))
    c[1].metric("Anomaly", num(asum["anomaly_windows"]))
    c[2].metric("Early warning", num(asum["early_warning_windows"]))
    c[3].metric("Benign spikes filtered", num(asum["benign_volume_spikes"]))
    c[4].metric("Run time", f"{asum.get('elapsed_seconds', 0):.1f} s")
    if vm.get("ground_truth_available"):
        c = st.columns(4)
        c[0].metric("Alert windows flagged (recall)", pct(vm["window_recall"]))
        c[1].metric("Flagged windows with alerts (precision)", pct(vm["window_precision"]))
        c[2].metric("F1", num(vm["window_f1"], 3))
        c[3].metric("Alert lines inside flagged windows", pct(vm["alert_event_recall"]))

    dd = D.windows_daily(out)
    order = ["anomaly windows", "early_warning windows", "windows with labelled alerts (evaluation only)"]
    hover = alt.selection_point(fields=["day"], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(dd, title="Windows per day", height=280).encode(
        x=alt.X("day:T", title=None), y=alt.Y("windows:Q", title="windows per day"),
        color=alt.Color("series:N", scale=alt.Scale(domain=order, range=SERIES[:3]), title=None))
    lines = base.mark_line(strokeWidth=2)
    pts = base.mark_point(size=60, filled=True).encode(opacity=alt.condition(hover, alt.value(1), alt.value(0)))
    rule = (alt.Chart(dd).transform_pivot("series", value="windows", groupby=["day"]).mark_rule(color="#c2c2c2")
            .encode(x="day:T", opacity=alt.condition(hover, alt.value(1), alt.value(0)),
                    tooltip=[alt.Tooltip("day:T")] + [alt.Tooltip(f"{s}:Q") for s in order]).add_params(hover))
    st.altair_chart(lines + pts + rule, width="stretch")

    st.subheader("Top flagged windows with evidence")
    evid = D.jload(out, "anomaly/anomaly_evidence.json")[:25]
    st.dataframe(pd.DataFrame([{
        "window": e["window_start"][:16].replace("T", " "), "class": e["classification"],
        "score": round(e["anomaly_score"], 1), "errors": e["error_events"], "fatal": e["fatal_events"],
        "services": ", ".join(e.get("top_services", [])), "racks": ", ".join(e.get("top_racks", [])[:5]),
        "top message": (e.get("top_templates") or [""])[0][:120]} for e in evid]),
        hide_index=True, width="stretch", height=300)

    st.divider()
    st.subheader("W1 foundation: where, not only when")
    st.caption("Shared building blocks for later agents: chronological splits, keyword flags per template "
               "(proxy signals), and the same scoring per rack and per midplane.")
    if D.has(out, "anomaly/anomaly_events.parquet"):
        aev = D.parquet(out, "anomaly/anomaly_events.parquet")
        c = st.columns(4)
        c[0].metric("Rack / midplane anomaly events", num(len(aev)))
        c[1].metric("High severity", num((aev["severity"] == "high").sum()))
        c[2].metric("Flagged system windows covered", num(fsum.get("flagged_windows_with_events")),
                    f"of {num(fsum.get('flagged_system_windows'))}", delta_color="off")
        c[3].metric("Entity windows", num(sum(fsum.get("entity_windows", {}).values())))
        l, r = st.columns(2)
        top_racks = aev[aev["rack"].notna()].groupby("rack").size().nlargest(12).rename("events").reset_index()
        l.altair_chart(hbar(top_racks, "rack", "events", "Racks with the most anomaly events"), width="stretch")
        sev = aev.groupby(["entity_type", "severity"]).size().rename("events").reset_index()
        r.dataframe(sev, hide_index=True, width="stretch")
    if D.has(out, "template_flags.parquet"):
        tf = D.parquet(out, "template_flags.parquet")
        flagged = tf[tf[["is_corrected", "is_timeout_retry", "is_restart"]].any(axis=1)]
        with st.expander(f"Proxy keyword flags: {len(flagged)} templates (corrected errors, timeouts/retries, restarts)"):
            st.dataframe(flagged, hide_index=True, width="stretch")

# =========================================================================================================== #
# 3. Correlation
# =========================================================================================================== #
with tabs[3]:
    st.subheader("Correlation agent: which errors belong together, and what started them?")
    st.caption("ERROR+ lines in flagged windows become clues (event type × midplane × window). Clues close in time "
               f"(≤ {cs.get('config', {}).get('link_gap_minutes', 30):g} min) that share a place, an event type, a "
               "kernel→app cascade or a storm window are linked; connected clues form an incident. The root cause is "
               "the earliest rare error (rarity from train only).")
    c = st.columns(5)
    c[0].metric("Error lines", num(cs["error_lines_in_flagged_windows"]))
    c[1].metric("Clues", num(cs["clues"]))
    c[2].metric("Links", num(cs["links"]))
    c[3].metric("Incidents", num(cs["incidents"]))
    c[4].metric("Run time", f"{cs.get('elapsed_seconds', 0):.1f} s")

    l, r = st.columns(2)
    sc = pd.DataFrame(list(cs["incidents_by_scope"].items()), columns=["scope", "incidents"])
    l.altair_chart(hbar(sc, "scope", "incidents", "Incidents by scope"), width="stretch")
    lt = pd.DataFrame(list(cs["link_types"].items()), columns=["link type", "links"])
    r.altair_chart(hbar(lt, "link type", "links", "Links by type"), width="stretch")

    st.subheader("Evaluation against labelled alerts")
    try:
        ce = D.correlation_eval(out)
        show = ce.copy()
        for col in ["alert bursts detected", "root-cause rack correct", "... on multi-rack incidents",
                    "root-cause event type correct"]:
            show[col] = show[col].map(pct)
        show["incidents per alert burst"] = show["incidents per alert burst"].map(lambda v: num(v, 2))
        show["incidents with no labelled alert, per day"] = show["incidents with no labelled alert, per day"].map(
            lambda v: num(v, 2))
        show["incidents"] = show["incidents"].map(num)
        st.dataframe(show.set_index("part").T.astype(str), width="stretch")
        st.caption("Correct = matches the earliest labelled alert inside the incident. Burst = system alert burst. "
                   "Computed live from this run's files.")
    except Exception as e:  # noqa: BLE001
        st.warning(f"Evaluation unavailable for this run: {e}")
    with st.expander("Versions compared (full log)"):
        st.dataframe(pd.DataFrame({
            "": ["Incidents", "Incidents per burst", "No-alert incidents per day", "Root-cause rack correct",
                 "Root-cause event type correct"],
            "v1 window grouping (replaced)": ["904", "1.22", "1.23", "94.0%", "82.7%"],
            "v2 as delivered (15-min gap)": ["1,159", "1.46", "1.82", "97.2%", "88.9%"],
            "v2 adopted (30-min gap, train-only rarity, storm link)": ["991", "1.25", "1.54", "96.1%", "87.4%"]}),
            hide_index=True, width="stretch")

    st.subheader("Incident explorer")
    inc, idf = D.incidents(out)
    f1, f2 = st.columns([1, 3])
    scopes = f1.multiselect("Scope", sorted(idf["scope"].unique()), default=[])
    sort = f2.radio("Sort by", ["peak_score", "error_lines", "start"], horizontal=True)
    view = idf[idf["scope"].isin(scopes)] if scopes else idf
    view = view.sort_values(sort, ascending=(sort == "start"))
    st.dataframe(view, hide_index=True, width="stretch", height=280)
    pick = st.selectbox("Open an incident", view["incident_id"].head(300).tolist())
    if pick:
        i = next(x for x in inc if x["incident_id"] == pick)
        rc = i["root_cause"]
        st.markdown(f"**{pick}** · {i['scope']} · {i['start_time'][:19]} → {i['end_time'][:19]} "
                    f"({i['duration_minutes']:.0f} min)  \n{i['explanation']}")
        a, b = st.columns(2)
        a.markdown(f"**Root cause** (confidence **{rc['confidence']}**)  \n"
                   f"line {rc['line_id']} · {rc['time'][:19]} · {rc.get('node') or rc.get('rack') or 'system'} · "
                   f"{rc['service']} {rc['level']} · {rc['event_id']}  \n`{rc['message'][:200]}`  \n"
                   f"_{rc.get('confidence_reason', '')}_")
        b.markdown("**Links**  \n" + ", ".join(f"{k}: {v}" for k, v in i["links"].items()) +
                   f"  \n**Racks:** {', '.join(i['racks'][:20])}{' …' if len(i['racks']) > 20 else ''}")
        st.dataframe(pd.DataFrame(i["timeline"]), hide_index=True, width="stretch", height=240)

# =========================================================================================================== #
# 4. Prediction
# =========================================================================================================== #
with tabs[4]:
    tgt = pm["target"]
    st.subheader("Prediction agent: how serious is each new incident?")
    st.caption(f"5 minutes after an incident's first error it is rated High / Medium / Low for “severe” "
               f"(≥ {tgt['threshold']:g} labelled alert lines, the top quarter of train incidents), using only what is "
               "known at that moment. Model: " + pm["chosen_model"]["family"].replace("_", " ") +
               f", best of {pm.get('n_configs_tried', '–')} configurations by time-ordered cross-validation.")
    c = st.columns(5)
    c[0].metric("Test AUC", num(test.get("auc"), 3), "0.5 = coin flip", delta_color="off")
    c[1].metric("Test avg precision", num(test.get("average_precision"), 3),
                f"base rate {pct(test.get('base_rate'))}", delta_color="off")
    c[2].metric("High: really severe", pct(th.get("precision")),
                f"{th.get('true_severe', '–')} of {th.get('flagged', '–')}", delta_color="off")
    c[3].metric("High: false alarms", num(th.get("false_alarms")),
                f"{num(th.get('false_alarms_per_day'), 3)} per day over {num(test.get('days'), 1)} days", delta_color="off")
    c[4].metric("High+Medium: severe caught", pct(thm.get("recall")), f"precision {pct(thm.get('precision'))}",
                delta_color="off")

    st.subheader("Results by split")
    rows = []
    for key, label in (("train_val_out_of_fold", "train+val (out-of-fold)"), ("test", "test"), ("holdout", "holdout")):
        e = ev.get(key)
        if not e:
            continue
        h, hm = e["tiers"]["High"], e["tiers"]["High+Medium"]
        rows.append({"split": label, "incidents": e["n"], "severe": e["severe"], "base rate": pct(e["base_rate"]),
                     "AUC": num(e["auc"], 3), "avg precision": num(e["average_precision"], 3),
                     "High precision": pct(h["precision"]), "High recall": pct(h["recall"]),
                     "High false alarms / day": num(h.get("false_alarms_per_day"), 3),
                     "High+Med precision": pct(hm["precision"]), "High+Med recall": pct(hm["recall"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("High = act now (cut-off: ≥ 70% out-of-fold precision). Medium = watch (≥ 40%). Cut-offs are set on "
               "train+val only. The holdout is small; treat it as a rough check.")

    l, r = st.columns(2)
    l.altair_chart(tier_bar(pm["tier_counts"], "Ratings across all incidents"), width="stretch")
    fi = pd.DataFrame(pm["feature_importance"])[["label", "importance"]].head(10)
    r.altair_chart(hbar(fi, "label", "importance", "What drives the score (permutation importance)", fmt=".2f"),
                   width="stretch")

    st.subheader("Model comparison (tuned, time-ordered CV on train+val)")
    mc = pd.DataFrame(ev["model_comparison"])
    mc["features"] = mc["features"].map({"early": "first 5 min", "full_incident_reference": "whole incident (reference)"})
    mc["params"] = mc["params"].map(lambda p: ", ".join(f"{k}={v}" for k, v in p.items()))
    st.dataframe(mc[["features", "family", "cv_ap", "cv_auc", "test_auc", "test_ap", "holdout_auc", "chosen", "params"]],
                 hide_index=True, width="stretch")
    st.caption("“Whole incident” uses data known only after the incident ends; it is a reference, not usable live.")

    rp = pd.DataFrame(pm["risk_patterns"]).fillna(0).astype(int)
    rp = rp[[t for t in TIER_ORDER if t in rp.columns]]
    with st.expander("Risk patterns per tier"):
        st.dataframe(rp, width="stretch")
        st.caption("Latency and resource-saturation patterns are text-based proxies (timeout/retry and corrected-"
                   "error messages); BGL has no latency or memory metrics.")

    st.subheader("Rated incidents")
    rf, fdf = D.forecast(out)
    f1, f2, f3 = st.columns(3)
    tiers = f1.multiselect("Tier", TIER_ORDER, default=["High"])
    spl = f2.multiselect("Split", ["train", "val", "test"], default=["test"])
    only_notes = f3.checkbox("Only incidents with an LLM note")
    v = fdf[fdf["tier"].isin(tiers or TIER_ORDER) & fdf["split"].isin(spl or ["train", "val", "test"])]
    if only_notes:
        v = v[v["llm_note"]]
    v = v.sort_values("risk_score", ascending=False)
    st.dataframe(v, hide_index=True, width="stretch", height=260)
    noted = fdf[fdf["llm_note"]].sort_values("risk_score", ascending=False)["incident_id"].tolist()
    options = list(dict.fromkeys(noted + v["incident_id"].head(300).tolist()))
    pick = st.selectbox("Open a rating", options)
    if pick:
        rec = next(x for x in rf if x["incident_id"] == pick)
        st.markdown(f"### {pick} · **{rec['risk_tier']}** (score {rec['risk_score']:.2f}) · {rec.get('scope')} · "
                    f"{rec['split']}")
        a, b = st.columns(2)
        a.markdown("**Why (drivers)**  \n" + "\n".join(f"- {d['text']}" for d in rec["drivers"]))
        a.markdown("**Risk pattern**  \n" + "\n".join(f"- {p['pattern']}: {p['because']}" for p in rec["risk_patterns"]))
        hint = rec.get("root_cause_hint") or {}
        if hint:
            a.markdown(f"**Likely root cause** (from correlation): line {hint.get('line_id')} · "
                       f"{hint.get('midplane') or hint.get('rack') or 'system'} · {hint.get('service')} · "
                       f"{hint.get('event_id')} · confidence {hint.get('confidence')}")
        note = rec.get("note")
        if note:
            src = "LLM" if note.get("source") == "llm" else "template"
            b.markdown(f"**Operator note ({src})**  \n**{note.get('headline', '')}**  \n"
                       f"{note.get('what_is_happening', '')}  \n_{note.get('why_this_rating', '')}_  \n"
                       "**Check first:**  \n" + "\n".join(f"- {s}" for s in note.get("check_first", [])))
        else:
            b.caption("No operator note: notes are written only for the top 5 High incidents of the test period.")
        st.markdown("**Evidence (first 5 minutes only)**")
        st.dataframe(pd.DataFrame(rec["evidence"]), hide_index=True, width="stretch")
        st.divider()
        advisor_panel(pick, key="pred")

    st.subheader("System risk gauge: will a new incident start in the next 60 minutes?")
    sr = D.jload(out, "prediction/system_risk.json")
    if sr.get("available"):
        s = pd.DataFrame(sr["series"])
        s["time"] = pd.to_datetime(s["time"])
        s = s[s["split"].isin(["test"])] if (s["split"] == "test").any() else s
        cut = sr["cutoffs"]
        line = alt.Chart(s, height=220).mark_line(strokeWidth=2, color=SERIES[0]).encode(
            x=alt.X("time:T", title=None), y=alt.Y("score:Q", title="score (test period)"),
            tooltip=[alt.Tooltip("time:T", format="%Y-%m-%d %H:%M"), "level", alt.Tooltip("score:Q", format=".2f"),
                     "recent_24h", alt.Tooltip("minutes_since:Q", format=",.0f")])
        rules = alt.Chart(pd.DataFrame({"y": [cut["elevated"], cut["guarded"]], "level": ["Elevated", "Guarded"]})
                          ).mark_rule(strokeDash=[4, 4], color=INK2).encode(y="y:Q", tooltip=["level", "y"])
        st.altair_chart(line + rules, width="stretch")
        rows = []
        for part, e in sr["evaluation"].items():
            for lvl, x in e["levels"].items():
                rows.append({"split": part, "level": lvl, "hours": x["hours"], "new incident within 60 min": pct(x["incident_rate"]),
                             "lift vs usual": f"{x['lift']:.2f}×", "AUC": num(e["auc"], 3)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(sr.get("honesty", ""))

# =========================================================================================================== #
# Scenarios & limits
# =========================================================================================================== #
with tabs[5]:
    st.subheader("Advisor agent: what should I do about this incident?")
    st.caption("Pick any incident. Its correlation and prediction results are sent as JSON to the Cerebras LLM, "
               "only when you click, which returns next best actions (restart a service, isolate a node card, "
               "clear or resubmit jobs, inspect hardware ...) with confidence, impact and expected recovery time, "
               "each citing real log lines. Follow-up questions stay about the same incident.")
    _, adv_df = D.forecast(out)
    f1, f2 = st.columns(2)
    a_tier = f1.multiselect("Tier", TIER_ORDER, default=["High"], key="adv-tier")
    a_split = f2.multiselect("Split", ["train", "val", "test"], default=["test"], key="adv-split")
    av = adv_df[adv_df["tier"].isin(a_tier or TIER_ORDER) & adv_df["split"].isin(a_split or ["train", "val", "test"])]
    av = av.sort_values("risk_score", ascending=False)
    labels = {r.incident_id: f"{r.incident_id} · {r.tier} {r.risk_score:.2f} · {r.pattern} · {r.scope} · {r.start[:16]}"
              for r in av.itertuples()}
    a_pick = st.selectbox("Incident", list(labels), format_func=labels.get, key="adv-pick")
    if a_pick:
        advisor_panel(a_pick, key="adv")

with tabs[6]:
    st.subheader("Each prediction scenario, and the metric that matters")
    srv = D.jload(out, "prediction/system_risk.json").get("evaluation", {})
    fc = test.get("foresight_check", {})
    st.dataframe(pd.DataFrame([
        {"scenario": "A. Early severity triage (main job)", "question": "An incident started 5 min ago. Is it serious?",
         "metric that matters": "High precision (false alarms page people)",
         "test result": f"AUC {num(test.get('auc'), 2)}; High {pct(th.get('precision'))} correct, "
                        f"{th.get('false_alarms', '–')} false alarms in {num(test.get('days'), 0)} days; "
                        f"High+Medium catches {pct(thm.get('recall'))}"},
        {"scenario": "B. Escalation", "question": "Not severe at minute 5: will it become severe?",
         "metric that matters": "recall (catch the few that grow)",
         "test result": f"AUC {num(fc.get('auc_on_not_yet_severe'), 2)} (weak)"},
        {"scenario": "C. System risk gauge", "question": "Will a new incident start within 60 min?",
         "metric that matters": "lift in Elevated hours",
         "test result": f"AUC {num(srv.get('test', {}).get('auc'), 2)}, Elevated lift "
                        f"{srv.get('test', {}).get('levels', {}).get('Elevated', {}).get('lift', 0):.1f}×; "
                        f"holdout AUC {num(srv.get('holdout', {}).get('auc'), 2)}"},
        {"scenario": "D. Onset forecast", "question": "Will an alert start within 30 min?",
         "metric that matters": "AUC vs 0.5", "test result": "AUC 0.50 (chance), from evaluation/evaluate_windows.py"},
    ]), hide_index=True, width="stretch")

    st.subheader("Foresight check: is it triage or a forecast?")
    try:
        esc = D.escalation(out, float(tgt["threshold"]))
        c = st.columns(4)
        c[0].metric("Severe test incidents", num(esc["severe"]))
        c[1].metric("Already severe within 5 min", num(esc["already_severe_at_5min"]),
                    pct(esc["already_severe_at_5min"] / max(esc["severe"], 1)), delta_color="off")
        c[2].metric("Became severe later", num(esc["became_severe"]),
                    f"of {num(esc['not_yet_severe'])} not yet severe", delta_color="off")
        c[3].metric("AUC on not-yet-severe", num(esc.get("auc"), 2), "weak", delta_color="off")
        st.dataframe(pd.DataFrame([{"tier on not-yet-severe incidents": k, "flagged": esc[k]["flagged"],
                                    "became severe": esc[k]["correct"], "precision": pct(esc[k]["precision"]),
                                    "recall": pct(esc[k]["recall"])} for k in ("High", "High+Medium")]),
                     hide_index=True, width="stretch")
    except Exception as e:  # noqa: BLE001
        st.warning(f"Escalation check unavailable for this run: {e}")

    st.subheader("Why forecasting scores low on BGL")
    st.markdown(
        "- **94%** of alert onsets are system-wide: 10+ midplanes start alerting in the same 10 minutes.\n"
        "- **91%** of affected midplanes log nothing in the 30 minutes before an alert.\n"
        "- Most severe incidents are **already severe in their first 5 minutes** (see above).\n"
        "- Five different model types (logistic regression, gradient boosting, random forest, XGBoost, a statistical "
        "score) all land near chance on forecasting, while the same method scores AUC "
        f"{num(test.get('auc'), 2)} on triage. The limit is the data, not the method.\n"
        "- **Caveat:** this shows that the *log messages* carry no warning. BGL has no sensor (temperature, voltage, "
        "memory error counters) or workload data; with such data the same pipeline could be retrained to forecast.")
    st.success("How to present it: **early severity triage** — within 5 minutes of a new incident, the agent says how "
               f"serious it is ({pct(th.get('precision'))} of High ratings correct on test), with evidence, drivers and "
               "an operator note. It does not claim to predict failures before they appear.")

    st.subheader("What the LLM does")
    nt = pm.get("notes", {})
    st.markdown(
        f"- Writes the operator note for the **top 5 High** incidents only ({nt.get('from_llm', 0)} from the LLM, "
        f"{nt.get('from_template', 0)} from the template this run). It **never decides a rating**.\n"
        "- Gets first-5-minute facts only (drivers, pattern, root-cause line, counts), no labels.\n"
        "- Temperature 0 (same facts → same note), disk cache, capped at 5 new calls per run; a template note is "
        "used when no key is set.")
