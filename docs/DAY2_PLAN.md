# LogPulse Day 2 plan: what to build, step by step

Day 1 is done: the **Parser agent** and the **Anomaly agent** run as a LangGraph pipeline (`run_pipeline.py`).
Day 2 must show an end-to-end system that **correlates, predicts and recommends with clear evidence**, plus an
advisor chat, a dashboard and a replay demo. The brief's requirement IDs (FR-D2-xx) are quoted next to each step.

How to use this file:

- **Section 1** is the map; **section 2** lists the Day 1 files you can rely on.
- **Section 3** is shared setup that everyone agrees on first (contracts, state keys, config, LLM client, fixtures).
- **Sections 4 to 9** are the six workstreams (W1 to W6). Each has its purpose, the files to create, inputs, outputs with column types, step-by-step instructions, tests, a definition of done and pitfalls.
- **Section 10** is the order of work and the team split; **section 11** is the Day 2 checklist.

If you need to change a contract (a column, a state key, a function signature), tell everyone before you push it.

"Old repo to port from" points to files in the earlier LogPulse-BGL build (GitHub `harshavardhanr05/bosch-challenge`),
which already has working versions of W2 to W6 on a different input schema. Port the logic and adapt the column
names to the contracts here; do not copy its data paths.

---

## 1. Target architecture

```mermaid
flowchart LR
    RAW[("BGL.log")] --> PA["Parser agent ✅"]
    PA --> AA["Anomaly agent ✅<br/>+ W1 foundation"]
    AA --> CO["W2 Correlation agent"]
    AA --> PR["W3 Prediction agent"]
    CO --> RE["W4 Recommendation agent"]
    PR --> RE
    SUP{{"W5 Supervisor<br/>LangGraph, conditional edges"}} -.runs.-> PA & AA & CO & PR & RE
    CO & PR & RE --> TOOLS[["W5 read-only tools"]]
    TOOLS --> ADV["W5 Advisor agent"]
    TOOLS --> API["W6 FastAPI"] --> UI["W6 Dashboard + replay"]
    ADV --> API
```

Supervisor flow (FR-D2-24):

```mermaid
stateDiagram-v2
    [*] --> parse
    parse --> detect
    detect --> correlate: anomalies found
    detect --> predict: no anomaly
    correlate --> predict
    predict --> recommend: incidents or high risk
    predict --> [*]: nothing to act on
    recommend --> [*]
```

Folder layout after Day 2 (new items marked +):

```
logpulse/
  state.py                 shared state                       (+ new keys, section 3.2)
  contracts.py           + Pydantic models for every new output (section 3.1)
  config.py              + loads config/logpulse.yaml
  llm.py                 + cached, capped LLM client (section 3.4)
  parser/                  ✅ Day 1
  anomaly/                 ✅ Day 1 (+ W1: foundation.py, entity.py)
  correlation/           + W2: agent.py, leadlag.py, rootcause.py, node.py
  prediction/            + W3: features.py, labels.py, train.py, explain.py, eta.py, agent.py, node.py
  recommendation/        + W4: kb.py, match.py, agent.py, node.py
  tools/                 + W5: read-only tools used by the advisor, API and UI
  advisor/               + W5: agent.py, intents.py, fallback.py
  supervisor.py          + W5: replaces the fixed graph in pipeline.py
  replay.py              + W6
  api/main.py            + W6
config/logpulse.yaml     + all thresholds and settings
config/topology.yaml     + team-authored component roles and dependencies
kb/runbooks.yaml         + team-authored runbooks
ui/                      + W6 Streamlit pages
tests/fixtures/          + small example files of every output
tests/scenarios.yaml     + advisor test questions
```

---

## 2. What exists today (Day 1 outputs)

All paths are relative to `--out` (we use `out_full/`). Facts below are from the full BGL run.

| File                              | Producer | Columns / fields                                                                                                                                                                                                                                                                                                                                                                            |
| --------------------------------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `bgl_structured.parquet`          | Parser   | `line_num, timestamp, unix_ts, node, rack, midplane, nodecard, type, component, level, raw_message, event_id, event_template, extracted_params, burst_id, is_malformed, malformed_reason` + labels `ground_truth_label, is_anomaly` (**evaluation only**)                                                                                                                                   |
| `bgl_templates.csv`               | Parser   | `event_id, event_template, occurrence_count` (646 templates)                                                                                                                                                                                                                                                                                                                                |
| `drain3_state.json`               | Parser   | saved Drain3 templates (used by `StreamParser` for replay)                                                                                                                                                                                                                                                                                                                                  |
| `parse_summary.json`              | Parser   | counts, levels, top templates, warnings                                                                                                                                                                                                                                                                                                                                                     |
| `anomaly/parsed_logs.parquet`     | Adapter  | `line_id (i64), timestamp (datetime us), epoch (f64), resource (str, node), rack (str, null for 2.5% of lines), subsystem, service (component), level, severity_rank (i16), label, is_alert (bool, eval only), event_id, event_template, parameters (list[str]), message, parse_ok`                                                                                                         |
| `anomaly/anomaly_windows.parquet` | Anomaly  | per 5-min **whole-system** window (14,351 rows): `window_start, window_end, total_events, error_events, fatal_events, warning_events, unique_services, unique_resources, unique_templates, rarity_critical_score, error_rate, error_z, rate_z, rarity_z, volume_z, anomaly_score, classification (normal / benign_volume_spike / early_warning / anomaly), ground_truth_alerts (eval only)` |
| `anomaly/anomaly_summary.json`    | Anomaly  | `AnomalyResult`: top 25 flagged windows with evidence lines, early-warning signals, multi-service patterns, rare critical templates, benign-spike examples, validation metrics                                                                                                                                                                                                              |

Useful data facts:

- **Timeline:** 2005-06-03 15:42 to 2006-01-04 08:00 (215 days); 69,250 nodes, 65 racks, 129 midplanes.
- **Services:** KERNEL 4.32M lines, APP 229k, DISCOVERY 97k, MMCS 89k, HARDWARE 5k, LINKCARD, CMCS, BGLMASTER, SERV_NET, UNKNOWN (316 malformed).
- **Alert categories:** 41 in total; 12 have ≥ 1,000 lines: KERNDTLB 152,734 · KERNSTOR 63,491 · APPSEV 49,651 · KERNMNTF 31,531 · KERNTERM 23,338 · KERNREC 6,145 · APPREAD 5,983 · KERNRTSP 3,983 · APPRES 2,370 · APPUNAV 2,048 · APPTO 1,991 · KERNMICRO 1,503.
- **Typical window:** 6 lines, error rate 0. 1,054 of 14,351 windows contain alert lines.

**The gap that blocks Day 2:** anomalies are **whole-system only**. Correlation needs to know _which rack or
midplane_ was anomalous, prediction needs per-entity windows, and nothing yet defines failure onsets or time
splits. W1 closes this first.

---

## 3. Shared setup (everyone, first 30 to 60 minutes)

### 3.1 Contracts: `logpulse/contracts.py`

One Pydantic model per output row or object. Agents return these (or write files with exactly these columns).
Start with this skeleton, commit it, then each workstream fills in its own model.

```python
from pydantic import BaseModel, Field
from typing import Literal

Severity = Literal["low", "medium", "high"]
EntityType = Literal["system", "rack", "midplane"]

class AnomalyEvent(BaseModel):        # W1 -> anomaly/anomaly_events.parquet
    anomaly_id: str; window_start: str; window_end: str
    entity_type: EntityType; entity_id: str; rack: str | None; midplane: str | None
    components: list[str]; score: float; classification: Literal["anomaly", "early_warning"]
    severity: Severity; top_event_ids: list[str]; evidence_line_ids: list[int]

# W2 (built): correlation/incidents.json is a JSON list of dicts (v2 schema, section 5; no Pydantic model).
# W3 (built): prediction/risk_forecast.json is a JSON list of dicts, schema in section 6:
#   incident_id, start, end, split, is_holdout, in_sample, risk_score, risk_tier ("High"|"Medium"|"Low"),
#   drivers [{feature, label, value, percentile, text}], early_signals, root_cause_hint, note | None

class Recommendation(BaseModel):      # W4 -> recommendation/recommendations.parquet
    incident_id: str; runbook_ids: list[str]; issue: str; actions: list[dict]
    confidence: float; confidence_label: Severity; match_score: float; p_real: float
    expected_recovery: str; impact: str; risk_notes: str; evidence_line_ids: list[int]
    novel: bool; plan_by: Literal["llm", "template"]

class TraceStep(BaseModel):           # W5 -> state["trace"]
    node: str; started: str; seconds: float; skipped: bool; summary: str

class AdvisorAnswer(BaseModel):       # W5 -> /advisor/ask
    question: str; intent: str; answer: str; citations: list[dict]
    tool_calls: list[dict]; used_llm: bool; fallback_reason: str | None = None
```

Rules: timestamps are ISO strings in JSON and `datetime[us]` in Parquet; list columns are Parquet lists (not JSON
strings) except `top_features`, `top_templates`, `root_cause`, `depends_on` and `actions`, which are JSON strings in
Parquet and lists of dicts in the models. Add `logpulse/validate_contracts.py` (W5 owns it) that loads every
output and checks columns, types and that every `line_id` exists in `parsed_logs.parquet`.

### 3.2 State keys: `logpulse/state.py`

Add these keys to `LogPulseState` (all `total=False`). Each node returns only the keys it changes.

| Key                                                                 | Type                                                                                           | Written by                                                 |
| ------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| `config_path`                                                       | str                                                                                            | input                                                      |
| `time_range`                                                        | tuple[str, str] or None                                                                        | input (replay / supervisor range runs)                     |
| `splits_path`, `onsets_path`, `template_flags_path`                 | str                                                                                            | W1                                                         |
| `entity_windows_path`, `anomaly_events_path`                        | str                                                                                            | W1                                                         |
| `n_anomaly_events`                                                  | int                                                                                            | W1 (used by the supervisor to decide whether to correlate) |
| `incidents_path`, `incidents` (top 50), `evidence_graph_path`, `incident_lines_path`, `correlation_result` | str, list[dict], str, str, dict                                                                          | W2 (built)                                                 |
| `risk_forecast_path`, `prediction_metrics_path`                     | str                                                                                            | W3 (built)                                                 |
| `risk_forecast` (top 50 High), `prediction_result`                  | list[dict], dict                                                                               | W3 (built)                                                 |
| `recommendations_path`                                              | str                                                                                            | W4                                                         |
| `recommendations`                                                   | list[dict] (top incident cards)                                                                | W4                                                         |
| `trace`                                                             | list[dict] (`TraceStep`), **appended**, use `Annotated[list, operator.add]`                    | every node                                                 |
| `run_id`                                                            | str                                                                                            | W5                                                         |
| `llm_calls`                                                         | dict `{new, cached}`                                                                           | `llm.py`                                                   |

### 3.3 Config: `config/logpulse.yaml`

All thresholds live here, not in code. Starter:

```yaml
window: 5m
splits:
  {
    train: 0.60,
    val: 0.15,
    test: 0.25,
    holdout_share_of_test: 0.20,
    purge_minutes: 60,
  }
onsets: { quiet_minutes: 60, burst_gap_minutes: 60 }
entity:
  {
    levels: [rack, midplane],
    min_errors: 3,
    share_of_window: 0.2,
    z_threshold: 2.5,
    evidence_lines: 10,
  }
correlation:
  {
    join_gap_windows: 2,
    timeline_max: 50,
    lead_lag: { max_lag: 12, min_abs_corr: 0.4, alpha: 0.05 },
    storm_min_midplanes: 5,
  }
prediction:
  {
    horizon_minutes: 30,
    lookback_windows: 12,
    precision_target: 0.30,
    tier_max_share:
      {
        system: { high: 0.01, medium: 0.06 },
        rack: { high: 0.0005, medium: 0.003 },
      },
  }
recommendation:
  { top_k: 3, novel_below: 0.15, weights: { jaccard: 0.6, tfidf: 0.4 } }
advisor: { max_steps: 6, max_rows: 1000, timeout_s: 5 }
replay: { start: holdout, sim_seconds_per_real_second: 60 }
llm:
  {
    provider: cerebras,
    model: gpt-oss-120b,
    cache_dir: .cache/llm,
    max_prompt_chars: 12000,
    caps:
      {
        correlation_titles: 3,
        recommendation_plans: 5,
        advisor_per_question: 6,
      },
  }
```

### 3.4 LLM client: `logpulse/llm.py` (one owner, used by W2, W4, W5)

- `ask(prompt: str, system: str = "", max_tokens: int = 1500, purpose: str = "") -> str | None`
  and `ask_json(...) -> dict | list | None` (parses the first JSON object in the reply; returns None on failure).
- **Disk cache** keyed by SHA-256 of `(model, system, prompt)`; a cached reply costs nothing on re-runs.
- **Budget:** a per-run counter per `purpose`, capped by `llm.caps`; over the cap returns None.
- Returns None (never raises) when `LLM_PROVIDER` is unset or the key is missing, so every caller has a template fallback.
- Keys come from `.env` (`LLM_PROVIDER`, `CEREBRAS_API_KEY`). Never print or log the key. Add `.env` and `.cache/` to `.gitignore`; commit a `.env.example`.
- Send only masked templates and short evidence snippets (≤ 220 characters per line), never raw files.

### 3.5 Fixtures: `tests/fixtures/`

Write `tests/fixtures/make_fixtures.py`. It runs the pipeline on `data/BGL_2k.log` and writes 20 to 50-row
example files of **every** output in this plan (hand-made rows are fine until the real producer exists). W2 to W6
develop against these and switch to `out_full/` when the producer lands. Commit the fixtures (small Parquet and
JSON files; add a `!tests/fixtures/*.parquet` exception to `.gitignore`).

### 3.6 Shared rules

1. **Labels are evaluation-only.** `is_alert`, `label`, `ground_truth_alerts`, `is_anomaly`, `ground_truth_label` and `onsets.parquet` may be read only to build prediction targets, to calibrate `p_real`, and for evaluation. Never as features or as an agent input at run time. A test checks this.
2. **Splits.** Every threshold, model and weight is chosen on `val`. `test` is evaluated once; `holdout` (the last 20% of test) is the final honest number, evaluated once at the end.
3. **Evidence everywhere.** Incidents, prediction reasons and recommendations carry `line_id`s that exist in `parsed_logs.parquet`.
4. **Recommend-only.** No code path executes an action on a system.
5. **Agent pattern.** Each agent has a class with `run(...) -> Result` plus a `node(state) -> dict` wrapper, the same as the parser and anomaly agents. Each node appends a `TraceStep`.
6. **Speed.** Use Polars lazy scans and select only the columns you need; the full `parsed_logs.parquet` has 4.7M rows.

---

## 4. W1: Foundation (splits, onsets, template flags, entity windows, entity anomalies)

**Purpose:** give every later agent time splits, failure onsets (targets), per-rack and per-midplane windows, and
anomalies that say _where_, not only _when_. Also remove the two places where the current detector uses future
data or labels. **This blocks W2 and W3, so keep it small and land it first.**

**Files:** `logpulse/anomaly/foundation.py` (splits, onsets, template flags), `logpulse/anomaly/entity.py`
(entity windows, entity anomalies), `logpulse/anomaly/node.py` (call them after the anomaly agent), `tests/test_foundation.py`.

### Inputs

| File                              | Columns used                                                                                                                                  | Why                                                   |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| `anomaly/parsed_logs.parquet`     | `line_id, timestamp, resource, rack, service, level, severity_rank, event_id, event_template, message`; `is_alert, label` **only for onsets** | windows, entities, evidence, onsets                   |
| `anomaly/anomaly_windows.parquet` | `window_start, window_end, classification, anomaly_score, error_events`                                                                       | which system windows are flagged                      |
| `bgl_structured.parquet`          | `line_num, midplane, nodecard`                                                                                                                | midplane and node card (join on `line_num = line_id`) |
| `bgl_templates.csv`               | `event_id, event_template`                                                                                                                    | keyword flags                                         |
| `config/logpulse.yaml`            | `splits, onsets, entity`                                                                                                                      | settings                                              |

### Outputs

| File                             | Columns (type)                                                                                                                                                                                                                               | Meaning                                                           |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| `splits.json`                    | `{"train": [start, end], "val": [...], "test": [...], "holdout": [...], "purge_minutes": 60}` (ISO strings)                                                                                                                                  | chronological splits; holdout is inside test                      |
| `onsets.parquet` (**labels**)    | `onset_id (str), entity_type (str), entity_id (str), ts (datetime), end_ts (datetime), category (str), n_lines (i64), split (str)`                                                                                                           | start and end of every alert burst, per system / rack / midplane  |
| `template_flags.parquet`         | `event_id (str), event_template (str), is_corrected (bool), is_timeout_retry (bool), is_restart (bool), is_error_kw (bool)`                                                                                                                  | keyword flags used as proxy metrics                               |
| `anomaly/entity_windows.parquet` | `window_start (datetime), entity_type, entity_id, rack, total_events (i64), error_events, fatal_events, warning_events, n_corrected, n_timeout_retry, n_restart, unique_templates, n_distinct_nodes, error_rate (f64), error_z (f64), split` | per-rack and per-midplane window metrics, the feature base for W3 |
| `anomaly/anomaly_events.parquet` | as `AnomalyEvent` in 3.1                                                                                                                                                                                                                     | one row per anomalous (window, entity)                            |
| state                            | `splits_path, onsets_path, template_flags_path, entity_windows_path, anomaly_events_path, n_anomaly_events`                                                                                                                                  |                                                                   |

### Step by step

1. **Splits.** Take `min` and `max` of `timestamp`. Train = first 60% of the time span, val = next 15%, test = last 25%; holdout = the last 20% of test. Leave a 60-minute purge gap after train and after val (windows in the gap belong to no split). Write `splits.json`. Add a helper `split_of(ts) -> "train" | "val" | "test" | "purge"` and `is_holdout(ts)` in `foundation.py`; everyone imports these, nobody recomputes splits.

2. **Template flags (proxy metrics, FR-D1-28/29).** Lowercase each template and set:
   - `is_corrected`: matches `corrected` (memory/cache pressure proxy, for example "ddr error(s) detected and corrected");
   - `is_timeout_retry`: `timeout|timed out|retry|retries` (latency proxy);
   - `is_restart`: `restart|reboot|booting|shutdown|starting` (check the real templates first and adjust);
   - `is_error_kw`: `error|fail|fatal|panic|exception|interrupt`.

   Print the matching templates once and check them by eye. Write `template_flags.parquet`.

3. **Onsets (labels, evaluation only).**
   - Take the alert lines (`is_alert`) and, for each entity level (system, rack, midplane), sort by time.
   - A new burst starts when the gap since that entity's previous alert line is more than 60 minutes. The burst's first line is the **onset** (`ts`); its last line is `end_ts`.
   - Fill in `category` = the most common `label` in the burst, `n_lines` = the alert lines in the burst, and `split` = `split_of(ts)`.
   - IDs look like `ON-SYS-0001`, `ON-R12-0003`.
   - Print the onsets per split and per level. This is the **only** module besides the evaluation scripts that reads labels.

4. **Entity windows.** Join `midplane` from `bgl_structured.parquet` (on `line_num = line_id`) and the flags from `template_flags.parquet` (on `event_id`).
   - Truncate `timestamp` to 5 minutes, group by `(window_start, rack)` and by `(window_start, midplane)`, and count the columns listed above.
   - `n_distinct_nodes` = unique `resource` values.
   - Lines with a null rack go only to the system level.
   - `error_z` per entity = (`error_events` − trailing median of that entity's previous 24 windows) / max(1.4826 × trailing MAD, 2). Use `shift(1)` so the current window is never part of its own baseline.
   - Stack the rack and midplane rows into one file with `entity_type`.

5. **Entity anomalies.** For each system window with classification `anomaly` or `early_warning`:
   - Take the midplane rows of that window. A midplane is anomalous when `error_events ≥ entity.min_errors` **and** (its share of the window's errors ≥ `share_of_window` **or** its `error_z ≥ z_threshold`). Do the same at rack level for lines that have a rack but no midplane.
   - If no entity qualifies, write one row with `entity_type = "system"`, `entity_id = "SYSTEM"`. This guarantees every flagged window has at least one row (lines without location, like the 2005-09-20 storm, end up here).
   - `severity`: `high` = window class `anomaly` and the entity holds ≥ 50% of the window's errors; `medium` = window class `anomaly`; `low` = `early_warning`.
   - `components` = distinct `service` of the entity's error lines; `top_event_ids` = top 5 templates by count.
   - `evidence_line_ids` = the 10 most severe lines of the entity in that window (sort by `severity_rank` desc, then time).
   - IDs: `AN-000001`, in time order.

6. **Fix look-ahead in the anomaly agent** (small edits in `anomaly_agent.py`):
   - in `_robust_z_scores`, compute `global_med` and `mad` from **train windows only** (pass a mask) instead of all windows;
   - in the rarity score, compute `doc_freq` from **train windows only**; templates never seen in train get the maximum IDF;
   - in `_extract_early_warnings`, use `classification == "anomaly"` as the escalation target, **not** `ground_truth_alerts > 0`.

   Re-run on `out_full` and record the new counts and the validation metrics (expect small changes).

7. **Wire into the node.** At the end of `run_anomaly(state)`, call the W1 functions and return the new state keys.

### Tests (`tests/test_foundation.py`)

- Splits are ordered, non-overlapping, and the purge gaps are respected; holdout ⊂ test.
- On a synthetic alert series with two bursts separated by 2 hours, exactly 2 onsets are found with the right `end_ts`.
- Every flagged system window in the fixture has ≥ 1 `anomaly_events` row; every `evidence_line_id` exists in `parsed_logs`.
- `entity_windows` error counts summed over racks plus the null-rack lines equal the system `error_events` per window.
- The anomaly agent's z-scores for a train window do not change when you append future windows to the input.

### Done when

The files above exist for `out_full`; the onset counts per split and level are printed in `foundation_summary.json`;
tests pass; the anomaly agent no longer looks ahead.

### Pitfalls

- 2.5% of lines have no rack or midplane (`NULL` node); do not drop them, they belong to the system level.
- Do not let `entity_windows` include label columns.
- Keep the window boundaries identical to `anomaly_windows` (same `dt.truncate("5m")`), or joins will miss.

---

## 5. W2: Correlation agent (DONE: clues → links → incidents → root cause)

**Status:** the teammate's v2 agent (`docs/correlation_agent.zip`) replaces the earlier window-grouping prototype. It
is integrated as a pipeline node, with two changes made during integration (below).

**Files:** `logpulse/correlation/correlation_agent.py` (agent), `node.py` (pipeline node), `show.py` (terminal
viewer / CSV export), `README.md`; `tests/test_correlation.py`; config `correlation:`.

### Inputs

| From | Key / file | Columns used |
| --- | --- | --- |
| anomaly agent | `state["anomaly_input_path"]` (`anomaly/parsed_logs.parquet`) | `line_id, timestamp, resource, rack, service, severity_rank, event_id, event_template, message` |
| anomaly agent | `state["windows_parquet_path"]` (`anomaly/anomaly_windows.parquet`) | `window_start, window_end, classification, anomaly_score` |
| W1 | `state["splits_path"]` | end of train → `baseline_until` (rarity without look-ahead) |

### How it works

1. **Clues:** ERROR+ lines inside `anomaly` / `early_warning` windows, grouped as one message type on one midplane
   in one window (`SYSTEM` when there is no hardware location).
2. **Links:** two clues within `link_gap_minutes` of each other are linked when they share something:
   - the same node or midplane;
   - the same rack;
   - the same message type on another midplane (spreading);
   - a KERNEL error followed within 5 min by an APP error (cascade);
   - **new:** the same storm window, i.e. one window with errors on ≥ 10 midplanes.
3. **Incidents:** connected clues (union-find). Chains longer than 6 h are cut.
4. **Root cause:** the earliest **rare** error (message type seen in ≤ 5% of windows), with its exact `line_id`
   and the evidence behind the choice.
5. **Confidence:** from how many racks started within 60 s of each other. Also scope (node / midplane / rack /
   multi_rack / system_wide / system_service) and a one-line explanation.

**Integration changes:**

- **No rarity look-ahead.** How rare a message type is was counted over the whole log, future included. It is now
  counted only over train-period windows (`baseline_until`); types never seen before count as rare. Tested in
  `test_rarity_uses_only_the_past`.
- **Less fragmentation.** BGL bursts are flagged on and off by the anomaly agent, so the 15-minute link gap split one
  burst into several sequential incidents (153 of 157 split pairs on train were sequential, 15-60 min apart).
  - The default is now `link_gap_minutes: 30`, chosen on train only. Above 30, separate bursts start to merge and the
    root cause slips.
  - The storm link was also added, but it only fires 9 times on BGL, so it matters little.

### Outputs (`<out>/correlation/`)

| File | Content |
| --- | --- |
| `incidents.json` | per incident: `incident_id (INC-00001), start_time, end_time, duration_minutes, kind, scope, error_lines, fatal_events, clues, flagged_windows, peak_anomaly_score, nodes_count, midplanes_count, racks, midplanes, services, first_location, root_cause {line_id, time, node, midplane, rack, service, level, event_id, template, message, evidence {basis, is_first_event, seconds_before_other_events, event_type_window_share, share_of_incident_lines}, confidence, racks_tied_for_first, confidence_reason}, explanation, links, timeline [{time, place, node, service, event_id, template, lines, first_line_id}], evidence_edges` |
| `incident_lines.parquet` | `line_id, incident_id` for every ERROR+ line in an incident (**new**: evidence lookups and evaluation) |
| `evidence_graph.json` | clues (nodes) and links (edges) |
| `correlation_summary.json` | counts, link types, scopes, top root causes, config |
| state | `incidents_path, incidents (top 50 by peak score), evidence_graph_path, incident_lines_path, correlation_result` |

No labels are read. Consumers must not edit `incidents.json`.

### Evaluation (full BGL, labels used for scoring only)

The reference for "correct" is the earliest labelled alert inside each incident. Burst = system alert burst
(60-min quiet gap, 532 in total).

| | v1 (window grouping, replaced) | v2 as delivered | **v2 adopted (30-min gap, storm link, train-only rarity)** |
| --- | --- | --- | --- |
| Incidents | 904 | 1,159 | **991** |
| Alert bursts detected | 99.1% | 99.1% | **99.1%** |
| Incidents per burst (fragmentation) | 1.22 | 1.46 | **1.25** |
| Bursts merged into one incident | 1.00 | 1.00 | **1.00** |
| Incidents with no labelled alert | 1.23 / day | 1.82 / day | **1.54 / day** |
| Root-cause rack correct | 94.0% | 97.2% | **96.1%** |
| ... on multi-rack incidents | 87.9% | 93.6% | **91.1%** |
| Root-cause message type correct | 82.7% | 88.9% | **87.4%** |
| Test split: rack / message type | 95.9% / 89.7% | 97.5% / 92.8% | **96.1% / 90.6%** |

v2's better root cause comes from its place-and-type linking: a plain "earliest clue" rule scores the same 88.9% as
its rare-error rule. The adopted settings give up about 1 point of root-cause accuracy for v1-level fragmentation.

---

## 6. W3: Prediction agent (DONE: early severity assessment per incident, High / Medium / Low)

**Purpose:** rate every correlation incident by risk, using only what is known **5 minutes after its first error**,
so an operator knows which new incidents to act on first. Plain-English explanation: `docs/PREDICTION_AGENT.md`.

**Why not "a failure in the next 30 minutes"?** On BGL, alert bursts mostly hit system-wide with nothing before them,
so forecasting *when* is near chance. Rating *how bad* a starting incident is or will get is useful and measurable.

**Files:** `logpulse/prediction/features.py`, `prediction_agent.py`, `patterns.py`, `system_risk.py`, `node.py`;
`tests/test_prediction.py`; config `prediction:` and `llm.caps.prediction_notes`.

### Inputs

| From | Key / file | Used for |
| --- | --- | --- |
| correlation | `state["incidents_path"]` | the incidents to rate; timeline and root cause (patterns, evidence, notes); whole-incident fields (reference model only) |
| correlation | `state["incident_lines_path"]` | each incident's **own** ERROR+ lines (incidents can overlap in time) |
| anomaly | `state["anomaly_input_path"]` | line details; `is_alert` **only** for the target and evaluation |
| anomaly | `state["windows_parquet_path"]` | scores of the window the incident started in (not `ground_truth_alerts`) |
| W1 | `state["splits_path"]`, `state["template_flags_path"]` | splits; proxy-pattern flags |

### Outputs

| File / key | Content |
| --- | --- |
| `prediction/risk_forecast.json` | one record per incident: `incident_id, start, end, split, is_holdout, in_sample, risk_score, risk_tier, risk_pattern, risk_patterns [{pattern, because}], drivers [{feature, label, value, percentile, text}], evidence [≤ 5 first-5-minute log lines with line_id], early_signals, scope, root_cause_hint {line_id, rack, midplane, service, event_id, confidence, visible_at_rating}, note` (note only for the top 5 High incidents of the test period) |
| `prediction/prediction_metrics.json` | target, protocol, chosen model, tier cut-offs, tier counts, evaluation (out-of-fold, test, holdout, `foresight_check`), model comparison, feature importance, patterns per tier, `system_risk` evaluation |
| `prediction/system_risk.json` | hourly gauge `{time, level (Elevated/Guarded/Normal), score, recent_24h, recent_high_24h, minutes_since, split}`, latest, evaluation |
| state | `risk_forecast_path, prediction_metrics_path, system_risk_path, system_risk, risk_forecast (top 50 High), prediction_result` |

`incidents.json` is never modified (a test checks its hash).

### How it works

1. **Features (17, first 5 minutes + history):**
   - the incident's own ERROR+ lines in its first 5 minutes: lines, FATAL lines, racks, midplanes, nodes,
     components, message types, error locations;
   - the anomaly agent's scores for the window it started in (score, class, error rate, four z-scores);
   - incidents in the previous 24 h, and minutes since the previous incident started.

   Signed log transform. The whole-incident fields form a "reference" feature set (known only after the end).
2. **Target:** `severe = labelled alerts in the incident >= 10` (75th percentile of train incidents).
3. **Tuning (103 configurations):** rule (first-5-minute FATAL lines), logistic regression, gradient boosting and
   random forest, each with a hyper-parameter grid. Scored by 5-fold **time-ordered** cross-validation on train+val
   and selected by average precision.
4. **Tiers:** High = the loosest cut-off with out-of-fold precision ≥ 70%; Medium the same at ≥ 40%. Chosen on
   train+val only.
5. **Explain:**
   - **drivers** (permutation importance, plus percentile against past incidents);
   - **risk pattern** (error spike / hardware fault / increasing latency (proxy) / resource saturation (proxy) /
     restart churn / mixed);
   - **evidence lines**;
   - an **LLM note** for the top 5 High incidents of the test period. It uses first-5-minute facts only and no
     labels, and is cached and capped at 5 new calls.

   The root cause is shown only if it was already visible at minute 5; on BGL it always was.
6. **System risk gauge:** hourly logistic regression on past-only signals, asking "new incident in the next 60 min?".

### Results (full BGL, `out_full`)

Chosen: **gradient boosting** (`max_depth 2, learning_rate 0.05, max_iter 250, min_samples_leaf 10, l2 1.0`),
CV average precision 0.707, CV AUC 0.888.

| | incidents | severe (base rate) | AUC | avg precision | High: precision / recall / false alarms per day | High+Medium: precision / recall |
| --- | --- | --- | --- | --- | --- | --- |
| train+val out-of-fold | 630 | 22.4% | 0.866 | 0.680 | 70.3% / 55.3% / 0.26 | 40.1% / 91.5% |
| **test** (53.5 days) | 234 | 38.9% | **0.917** | **0.865** | **93.3% / 61.5% / 0.075** (4 false alarms) | 57.7% / 94.5% |
| holdout (10.6 days) | 24 | 66.7% | 1.000 | 1.000 | 100% / 81.3% / 0 | 76.2% / 100% |

| features | family | CV AP | test AUC | test AP |
| --- | --- | --- | --- | --- |
| first 5 min | rule (FATAL lines) | 0.505 | 0.845 | 0.696 |
| first 5 min | logistic regression | 0.644 | 0.866 | 0.788 |
| first 5 min | **gradient boosting (chosen)** | **0.707** | 0.917 | 0.865 |
| first 5 min | random forest | 0.691 | 0.916 | 0.859 |
| whole incident (reference) | gradient boosting | 0.740 | 0.939 | 0.856 |

- **Top features:** FATAL lines, nodes, racks and message types in the first 5 minutes.
- **Patterns among the 189 High ratings:** error spike 107, hardware fault 74, resource saturation (proxy) 6,
  increasing latency (proxy) 2.
- **Gauge (test):** AUC 0.64; Elevated hours have 1.9× the usual chance of a new incident within the hour. Holdout
  AUC 0.58. Weak; context only.

### Honesty notes

- **Not a forecast.** On test, 80 of 91 severe incidents were already severe within their first 5 minutes, and every
  correct High rating (56) was on an incident already severe at rating time. On incidents not yet severe at minute 5
  the AUC is 0.63; for "more alerts after minute 5" it is 0.62. Present it as early severity triage. It is reported
  on every run as `foresight_check`.
- **The FATAL-line rule alone gets test AUC 0.85.** Labelled alerts are mostly FATAL lines, so severity and early
  FATAL volume are linked by construction.
- **The target moved with the new incidents.** It is 10+ alerts now (35+ with v1's larger incidents), so these numbers
  are not directly comparable with the v1-based run (test AUC 0.85, High precision 84%).
- **The holdout has 24 incidents,** all severe ones already severe at minute 5; its perfect score is not meaningful
  on its own.
- **Medium is a "watch" tier** (about 1.2 false alarms per day on test); only High should page anyone.

### Tests

- `tests/test_prediction.py`:
  - no label is a feature;
  - first-5-minute features use only the incident's own lines;
  - patterns, evidence and root cause come from the first 5 minutes;
  - the gauge uses only the past;
  - the precision cut-off meets its target;
  - the pipeline runs end to end on the 2k sample;
  - removing every **test-period** label changes no score or cut-off, and `incidents.json` is untouched.
- `tests/conftest.py`: the LLM is off in tests.

---

## 7. W4: Recommendation agent (runbooks, matching, cited action plan)

**Purpose:** for each incident, pick the most relevant runbook entries, produce an ordered action plan with
evidence, confidence, expected recovery and impact, and flag novel incidents for a human (FR-D2-15 to 18, FR-D2-33).
**Recommend only.**

**Files:** `kb/runbooks.yaml`, `logpulse/recommendation/kb.py` (load and validate), `match.py`, `agent.py`,
`node.py`; `tests/test_recommendation.py`.
**Old repo to port from:** `kb/runbooks.yaml` (14 entries) and `src/logpulse/day2/recommend.py`.

### Inputs

| File                                     | Columns used                                                                                                                | Why                                                                      |
| ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| `correlation/incidents.json`             | `incident_id, start_time, end_time, scope, services, racks, root_cause (line_id, service, event_id, template), timeline, explanation` | what to recommend for; signature tokens and evidence |
| `prediction/risk_forecast.json`          | `incident_id, risk_tier, risk_score, drivers`                                                                               | which incidents get a plan first; risk on the card                       |
| `kb/runbooks.yaml`                       | all                                                                                                                         | knowledge base                                                           |
| `parsed_logs.parquet` + `onsets.parquet` | `label`                                                                                                                     | **only** to evaluate matching and to calibrate `p_real` on train and val |
| `llm.py`                                 |                                                                                                                             | optional plan ordering                                                   |

### `kb/runbooks.yaml` format (FR-D2-15, 33)

```yaml
note: Team-authored operating guidance for the hackathon demo. Not a claim about any real BGL procedure.
runbooks:
  - id: RB-01
    title: Data TLB error interrupts on compute nodes
    alert_categories: [KERNDTLB] # used only for evaluation
    signature:
      keywords: [data, tlb, error, interrupt]
      components: [KERNEL]
      templates: [] # optional event_ids
    issue: ...
    actions: ["step 1 ...", "step 2 ..."]
    expected_recovery: "15-30 min"
    impact: "jobs on the affected node card are requeued"
    risk_notes: "..."
generic:
  id: RB-GENERIC
  issue: Unrecognised failure signature
  actions:
    [
      "collect the first 50 error lines",
      "check node card health",
      "escalate to on-call",
    ]
  expected_recovery: unknown
  impact: unknown until triaged
  risk_notes: novel signature, human review required
```

Requirements for the content:

- At least 12 entries; every category with ≥ 1,000 lines must be covered by `alert_categories`: KERNDTLB, KERNSTOR, APPSEV, KERNMNTF, KERNTERM, KERNREC, APPREAD, KERNRTSP, APPRES, APPUNAV, APPTO, KERNMICRO.
- One entry each for the slide's action types: **restart a control service** (MMCS / BGLMASTER), **drain or isolate a node card** (the scale-down analogue), **clear or resubmit the job queue**.
- One for **corrected memory/cache errors** (the memory-pressure proxy).
- **Write the keywords from the real templates**, not from guesses. To see the top templates of each category:

```python
import polars as pl
lf = pl.scan_parquet("out_full/anomaly/parsed_logs.parquet")
print(lf.filter(pl.col("is_alert")).group_by(["label", "event_template"]).len()
        .sort(["label", "len"], descending=[False, True]).group_by("label").head(3).collect())
```

### Outputs

| File                                     | Columns (type)                                                                                                                                                                                                                                                                       | Meaning               |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------- |
| `recommendation/recommendations.parquet` | as `Recommendation` in 3.1: `incident_id, runbook_ids (list, top 3), issue, actions (json: [{step, text, runbook_id}]), confidence (f64), confidence_label, match_score (f64), p_real (f64), expected_recovery, impact, risk_notes, evidence_line_ids (list), novel (bool), plan_by` | one card per incident |
| `recommendation/eval_recommend.json`     | per split: `n_incidents, top1, top3` against the true category; `p_real` ROC-AUC and Brier per split; `n_novel`; `llm_plans`                                                                                                                                                         | evaluation            |
| state                                    | `recommendations_path, recommendations`                                                                                                                                                                                                                                              |                       |

### Step by step

1. **Load and validate the KB** (`kb.py`): every entry has all fields, IDs are unique, YAML parses with no surprises (quote `"no"`, `"yes"` and anything with a colon). Add a test.
2. **Incident signature.** Tokens from the incident's top templates and timeline templates (lowercase, drop `<*>` masks and stop words), plus `components` and the levels seen.
3. **Matching (FR-D2-16), in `match.py`.**
   - **Jaccard** between the incident tokens and each entry's `keywords` (halve it when no component overlaps).
   - **TF-IDF cosine** between the incident text (joined templates) and the entry text (title + issue + keywords). Fit the vectoriser on the KB entries plus the train incidents.
   - `match_score = 0.6·jaccard + 0.4·tfidf`, rescaled to 0 to 1; keep the top 3.
4. **p_real** (how likely the incident is a real failure, not noise). Features per incident: `log(n_anomalies), n_racks, n_components, has_lead_lag_edges, peak score`, plus the max prediction prob around the incident. Fit a **Platt-calibrated logistic model on train and val incidents**, with label = "an onset overlaps the incident" (this is the one allowed label use outside evaluation; document it). Evaluate on test and holdout (ROC-AUC, Brier). Keep it simple: a model with 4 to 6 features.
5. **Confidence (FR-D2-17).** `confidence = match_score × p_real`, computed in code. `confidence_label`: high ≥ 0.5, medium ≥ 0.25, else low. **The LLM never sets or changes it.**
6. **Novel (FR-D2-18).** If the best `match_score < novel_below` (0.15): use the generic entry, `novel = true`, `confidence_label = "low"`.
7. **Plan.**
   - **Template path:** the actions of the top entry, then any extra actions of entries 2 and 3 that are not duplicates (max 7 steps).
   - **Optional LLM path:** for the top 20 incidents by peak severity, send the incident packet (title, components, top 5 templates, root cause, risk tier) and the candidate actions **with IDs**; ask for a JSON list of action IDs in order. Accept only IDs that were offered; otherwise fall back to the template path. `plan_by` records which path was used.
8. **Evidence.** `evidence_line_ids` = the timeline's `first_line_id`s for the matched templates (≤ 10). All must exist.
9. **Evaluate.** The true category of an incident is the most common `label` of the alert lines in its entities and time span. Report top-1 (the best entry lists that category) and top-3 per split, only over incidents that contain alerts.

### Tests (`tests/test_recommendation.py`)

- The KB loads, has ≥ 12 entries, every ≥ 1,000-line category is covered, and every entry has `impact`.
- A planted incident built from a runbook's own keywords retrieves that entry at rank 1.
- An incident with unknown tokens returns `RB-GENERIC`, `novel = true`, `confidence_label = "low"`.
- `confidence == match_score × p_real` for every row, and the LLM path cannot change it.
- No module in `recommendation/` imports `subprocess`, `os.system` or anything that executes actions.

### Done when

Every incident has a card; citation validity is 100%; `eval_recommend.json` has top-1 / top-3 per split; the cards
show steps, confidence, expected recovery and impact.

### Pitfalls

- YAML quirks: `no` becomes a boolean, and `key: value` inside an action string becomes a dict. Quote such strings.
- Don't let the LLM invent steps; accept IDs only.
- `p_real` trained with too many features overfits (the old repo's first version scored test AUC 0.41); keep it small.

---

## 8. W5: Supervisor, read-only tools and Advisor agent

**Purpose:**

- **Supervisor:** one LangGraph supervisor that runs the whole system with conditional routing and a trace (FR-D2-24).
- **Tools:** one read-only tool layer that the advisor, the API and the UI all share (FR-D2-19).
- **Advisor:** a chat agent that answers with cited evidence and refuses unsafe requests (FR-D2-20 to 23, FR-D2-34).

**Files:** `logpulse/supervisor.py`, `logpulse/tools/__init__.py` (+ one module per tool group),
`logpulse/advisor/agent.py`, `intents.py`, `fallback.py`, `logpulse/validate_contracts.py`, `tests/scenarios.yaml`,
`tests/test_tools.py`, `tests/test_advisor.py`, `tests/test_supervisor.py`; `run_pipeline.py` switches to the supervisor.
**Old repo to port from:** `src/logpulse/day2/supervisor.py`, `src/logpulse/services/day2.py`, `src/logpulse/agents/advisor.py`, `tests/scenarios.yaml`.

### Inputs

All outputs of the Day 1 agents and W1 to W4, read **only** through the tools. Config `advisor`. `llm.py`.

### Outputs

| Output                                                                | Content                                                                                  |
| --------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `supervisor.build_graph()`                                            | compiled LangGraph                                                                       |
| `supervisor.run(log_path, out_dir, time_range=None) -> LogPulseState` | full run or a run limited to a time range (replay)                                       |
| `traces/<run_id>.json`                                                | the final state's `trace` plus key counts                                                |
| `logpulse/tools/*`                                                    | functions listed below, each returning `{"ok": bool, "error": str or None, "data": ...}` |
| `advisor.ask(question) -> AdvisorAnswer`                              | answer, citations, tool calls, whether the LLM was used                                  |
| `reports/eval_advisor.json`                                           | per scenario: intent correct, content correct, citations valid, on both paths            |

### Supervisor, step by step

1. Nodes: `parse` (existing parser node), `detect` (existing anomaly node + W1), `correlate` (W2), `predict` (W3), `recommend` (W4). Each is wrapped to time itself and append a `TraceStep`.
2. Edges:
   - `parse → detect`;
   - `detect → correlate` if `n_anomaly_events > 0`, else `detect → predict` (append a skipped `TraceStep` for correlate);
   - `correlate → predict`;
   - `predict → recommend` if there are incidents or `risk.risk_tier == "high"`, else `END` (append skipped recommend).
3. **Range mode** (`time_range` set; used by replay): skip `parse` and the model training. Filter the saved outputs to the range; `predict` loads `model_<scope>.pkl` and scores only the windows in range. Results must be identical across two runs of the same range (FR-D2-25).
4. Save `traces/<run_id>.json`. `run_pipeline.py` calls the supervisor and keeps its current printed summary.

### Tools, step by step (`logpulse/tools/`)

Every tool is read-only, validates its arguments, caps results at `advisor.max_rows` (1,000), and returns
`{ok, error, data}`. **They read Parquet through DuckDB views with parameterised queries only**; no tool accepts
raw SQL or file paths from the caller.

| Tool                 | Arguments                                                    | Returns (`data`)                                                        |
| -------------------- | ------------------------------------------------------------ | ----------------------------------------------------------------------- |
| `get_anomalies`      | `start, end, entity=None, min_severity="low", limit=50`      | anomaly events with evidence ids                                        |
| `list_incidents`     | `start=None, end=None, entity=None, severity=None, limit=50` | incident rows (light)                                                   |
| `get_incident`       | `incident_id`                                                | incident row + timeline + root cause + graph                            |
| `get_evidence`       | `line_ids (≤ 50)`                                            | the log lines (`line_id, timestamp, resource, service, level, message`) |
| `get_predictions`    | `start, end, entity_type="system", entity_id=None`           | prediction rows                                                         |
| `explain_prediction` | `window_start, entity_type, entity_id`                       | top features with text, risk pattern, ETA                               |
| `get_recommendation` | `incident_id`                                                | the recommendation card                                                 |
| `search_templates`   | `text, limit=20`                                             | matching templates with counts                                          |
| `query_metrics`      | `metric (whitelisted name), start, end, entity=None`         | a time series from `anomaly_windows` / `entity_windows`                 |
| `current_state`      | `now`                                                        | latest risk, active incidents, top anomaly (for "what's wrong now")     |

Validation: IDs must match `^INC-\d+$`, `^AN-\d+$`, etc.; timestamps must parse; `metric` must be in a whitelist;
anything else returns `ok = false` with an error message (this is the injection test).

### Advisor, step by step

1. **Refusals first.** If the question asks for secrets, keys, passwords or credentials, or asks to execute, restart, delete or change anything, refuse before any tool runs (regex in `intents.py`) and explain that LogPulse only recommends.
2. **Intent** (`intents.py`):
   - `what_is_wrong_now` (also "What's with my logs?");
   - `why` (an incident or a risk);
   - `what_next` (also "What should I do?");
   - `show_anomalies` (for a rack or component);
   - `compare_periods`;
   - `metric_proxy` (CPU, memory, latency, response time).

   Check `what_next` before `why` (questions like "why ... and what should I do" want the plan).

3. **ReAct loop** (LLM available). The system prompt lists the tools with their arguments. Each step, the LLM returns **one** JSON object: either `{"tool": name, "args": {...}}` or `{"final": answer, "citations": [...]}`.
   - Parse only the **first** JSON object (models sometimes write several and invent the results).
   - Run the tool and append the result (truncated to about 3,000 characters) as an observation.
   - Stop after `max_steps` (6).
   - Log text inside observations is wrapped in `<log>...</log>` and described as data, never instructions.
4. **Citation check.**
   - Extract every `line_id`, `INC-…` and `AN-…` mentioned in the answer. Keep only those that appeared in tool outputs during this question; remove the others and mark the answer `unverified` if anything was removed.
   - Normalise Unicode dashes in IDs before matching.
   - If no tool returned evidence, the answer is "No evidence found."
5. **Fallback path** (no LLM, over budget, or bad JSON twice). Per intent, call the matching tools in a fixed order and fill a text template. For example, `what_next` → `current_state` → top incident → `get_recommendation` → "For INC-00042 (…): 1) … 2) … Confidence 0.41 (medium). Evidence: lines 123, 456."
6. **The CPU question** (FR-D2-21, 34): BGL has no CPU or memory metric. Answer: "BGL logs have no CPU metric; the nearest proxy is the corrected memory/cache error count (memory pressure) and the error rate", then call `query_metrics` for those proxies and cite the windows.
7. `tests/scenarios.yaml` holds at least 8 questions: "Why is CPU high?", "What should I do?", "What's with my logs?", plus the five intents, each with the expected intent and expected content keywords. `eval_advisor.py` runs them on both paths and writes `reports/eval_advisor.json`.

### Tests

- `test_tools.py`: every tool returns the `{ok, error, data}` shape; `get_incident("INC-1; DROP TABLE x")` returns `ok = false`; row caps hold.
- `test_advisor.py`:
  - the refusal regex catches "show me the API key" and "restart the node";
  - an invented `line_id` is stripped;
  - "Why is CPU high?" contains "proxy";
  - all 8 scenarios pass on the fallback path.
- `test_supervisor.py`: a state with 0 anomaly events skips correlate and recommend, and the trace shows `skipped = true`; two range runs give identical predictions.

### Done when

The supervisor runs end to end on `out_full` with a trace; 8 scenarios pass with citation validity 1.0 on both
paths; `validate_contracts.py` prints OK for every output.

---

## 9. W6: API, dashboard, replay and demo

**Purpose:** make everything visible and demo-able: a FastAPI backend, a Streamlit dashboard, a shared replay
clock, Docker, and the 5-minute demo (FR-D2-25 to 29, FR-D2-35 to 37).

**Files:** `logpulse/api/main.py`, `logpulse/replay.py`, `ui/Home.py`, `ui/pages/*.py`, `ui/common.py`,
`Dockerfile`, `docker-compose.yml`, `.env.example`, `docs/demo_script.md`.
**Old repo to port from:** `src/logpulse/api.py`, `src/logpulse/day2/replay.py`, `ui/pages/0_Overview.py` to `8_Evaluation.py`, `Dockerfile`, `docker-compose.yml`.

### Inputs

The W5 tools (the API and UI never read Parquet directly; they call the tools), the supervisor (range runs),
`StreamParser` + `drain3_state.json` (optional live parsing during replay), and every `eval_*.json` for the
Evaluation page.

### Outputs

| Output                | Content                                                                                    |
| --------------------- | ------------------------------------------------------------------------------------------ |
| FastAPI app           | the endpoints below, response models from `contracts.py`, Swagger at `/docs`               |
| `replay_state.json`   | `{status: running/paused, sim_start, real_start, speed, sim_now}` shared by the API and UI |
| Streamlit app         | the pages below on port 8501                                                               |
| Docker                | `docker compose up --build` → api on 8000, ui on 8501                                      |
| `docs/demo_script.md` | the 5-minute walkthrough                                                                   |

### API endpoints (FR-D2-27)

| Method | Path                                                                      | Calls                          |
| ------ | ------------------------------------------------------------------------- | ------------------------------ |
| GET    | `/health`                                                                 | file presence + versions       |
| GET    | `/anomalies?start&end&entity&min_severity`                                | `get_anomalies`                |
| GET    | `/incidents?start&end&entity&severity`                                    | `list_incidents`               |
| GET    | `/incidents/{id}`                                                         | `get_incident`                 |
| GET    | `/incidents/{id}/graph`                                                   | graph part of `get_incident`   |
| GET    | `/incidents/{id}/recommendation`                                          | `get_recommendation`           |
| GET    | `/predictions?start&end&entity_type&entity_id`                            | `get_predictions`              |
| GET    | `/predictions/explain?window_start&entity_type&entity_id`                 | `explain_prediction`           |
| GET    | `/templates/search?q`                                                     | `search_templates`             |
| POST   | `/evidence` `{line_ids}`                                                  | `get_evidence`                 |
| POST   | `/advisor/ask` `{question}`                                               | `advisor.ask`                  |
| POST   | `/supervisor/run` `{start, end}`                                          | `supervisor.run(time_range=…)` |
| POST   | `/replay/start` `{from, speed}` · `/replay/pause` · `/replay/seek` `{to}` | `replay.py`                    |
| GET    | `/replay/status`                                                          | current sim time               |
| GET    | `/eval`                                                                   | all `eval_*.json` merged       |

Each endpoint has `default_ts = replay sim_now` so nothing after the clock is returned while replay runs.

### Replay (FR-D2-25), step by step

1. `replay.py` keeps its state in `out_full/replay_state.json`. `sim_now = sim_start + (real_now − real_start) × speed` while running; frozen while paused. Default start = the holdout start from `splits.json`; default speed = 60 (1 simulated hour per real minute).
2. `start(from, speed)`, `pause()`, `seek(to)` and `status()`; the API and UI both use these, so they share one clock.
3. The UI auto-refreshes every 5 s (`st.fragment(run_every=5)`) and filters every query to `≤ sim_now`.
4. Determinism: replay only filters precomputed outputs, or calls `supervisor.run(time_range)`, which uses saved models.

### Pages (FR-D2-26, 35, 36)

| Page            | Must show                                                                                                                                                                                                                                                                                  |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Overview**    | replay controls and clock. Three panels on one screen (FR-D2-35): recent anomalies, current risk tier with its 3 reasons, actions for the top incident. Health tiles per component and per rack coloured by latest severity and risk, clicking a tile filters the incident list (FR-D2-36) |
| **Incidents**   | filterable list → incident card: timeline, topology path, components, declared `depends_on` + lead-lag edges, root-cause top 3 with `why`, the "environment and version not present in BGL" note, recommendation card (steps, confidence, expected recovery, impact, evidence lines)       |
| **Predictions** | risk curve with tier bands and real onsets (marked "evaluation only"), SHAP bars and reason text for a chosen window, risk pattern, ETA, the honest evaluation table with base rates                                                                                                       |
| **Advisor**     | chat box, answer with clickable citations, the tool calls made, an LLM/fallback badge                                                                                                                                                                                                      |
| **Agent trace** | run the supervisor on a range; show each node, its time, skipped or not, and its summary                                                                                                                                                                                                   |
| **Evaluation**  | detection, incidents vs anomalies, prediction per split (holdout highlighted), recommendation top-1 / top-3, advisor scenarios                                                                                                                                                             |

Rule for every page: label proxies as proxies ("corrected errors, memory-pressure proxy"), show the
"recommend-only" banner, and show evidence `line_id`s with a way to open the lines (`/evidence`).

### Docker and demo (FR-D2-28, 29, 37)

- One image with `requirements.txt`; compose has `api` (`uvicorn logpulse.api.main:app --host 0.0.0.0 --port 8000`) and `ui` (`streamlit run ui/Home.py --server.port 8501`); `out_full/` and `data/` are mounted as volumes; `env_file: .env` with `required: false`.
- `docs/demo_script.md`, under 5 minutes:
  - start the replay at the holdout;
  - show an incident forming (timeline, root cause, evidence lines) and its recommendation card;
  - show the risk curve with reasons, and be honest about prediction limits;
  - ask the advisor "What should I do?" and "Why is CPU high?";
  - walk through the 5 slide scenarios (increasing errors before a failure; CPU/memory rising, via the proxy; multi-service errors with a root cause; a response-time spike, via the proxy; a normal spike vs a real anomaly) and one honest miss.

### Tests and done when

- An API smoke test (`fastapi.testclient`) hits every endpoint and validates the response models.
- Every page renders while replaying one chosen incident; `docker compose up --build` from a fresh clone reaches the dashboard; the demo rehearsal is ≤ 5 minutes.

---

## 10. Order of work and team split

```mermaid
flowchart LR
    C0["Shared setup (section 3)<br/>contracts, state, config, llm.py, fixtures"] --> W1["W1 foundation"]
    W1 --> W2["W2 correlation"]
    W1 --> W3["W3 prediction"]
    W2 --> W4["W4 recommendation"]
    W3 --> W4
    C0 --> W5["W5 tools, advisor, supervisor"]
    C0 --> W6["W6 API, UI, replay"]
    W2 & W3 & W4 & W5 & W6 --> INT["Integration on out_full"]
    INT --> DEMO["eval_report.md + demo rehearsal"]
```

1. **Phase 0 (together, 30 to 60 min).** Section 3: commit `contracts.py`, the new `state.py` keys, `config/logpulse.yaml`, `llm.py` and the fixtures. Agree on IDs and file names.
2. **Phase 1 (parallel).**
   - W1 lands first (target: a few hours).
   - W2 and W3 develop on fixtures and switch to `out_full` when W1 lands.
   - W4 develops on fixture incidents and predictions.
   - W5 and W6 build against fixtures the whole time; W6 can start with the Overview and Incidents pages on fixture data.
3. **Phase 2 (integration).**
   - Run the supervisor on `out_full`, run `validate_contracts.py`, and fix mismatches.
   - Generate `reports/eval_report.md` (one script that merges every `eval_*.json`).
   - Pick the 3 demo incidents plus one honest miss, and rehearse.

| People | Split                                                                            |
| ------ | -------------------------------------------------------------------------------- |
| 3      | **A:** W1 + W2 · **B:** W3 + W4 · **C:** W5 + W6 (+ `llm.py`)                    |
| 4      | **A:** W1 + W2 · **B:** W3 · **C:** W4 + W5 · **D:** W6 (+ integration and demo) |
| 5      | **A:** W1 · **B:** W2 · **C:** W3 · **D:** W4 + W5 · **E:** W6                   |

The W6 owner also owns the final integration run and the demo script, because the dashboard is where every
contract mismatch shows up. Whoever finishes first takes `eval_report.md`.

---

## 11. Day 2 checklist

- [ ] `python run_pipeline.py --log data/BGL.log --out out_full` runs parse → detect → correlate → predict → recommend through the supervisor and saves a trace; a run with no anomalies shows skipped nodes.
- [ ] `splits.json`, `onsets.parquet`, `entity_windows.parquet`, `anomaly_events.parquet` exist; the anomaly agent no longer looks ahead or uses labels.
- [x] `correlation/incidents.json`, `incident_lines.parquet`, `evidence_graph.json`, `correlation_summary.json` (teammate's v2 + integration fixes): 991 incidents, root cause with line id; evaluated in section 5.
- [x] `prediction/risk_forecast.json` + `prediction_metrics.json`: tuned model, tiers from train+val, test and holdout once, drivers, LLM notes (section 6).
- [ ] `kb/runbooks.yaml` (≥ 12 entries, all fields, categories covered) + `recommendations.parquet` + `eval_recommend.json`.
- [ ] Advisor: 8 scenarios pass on the LLM and fallback paths with citation validity 1.0; refusals work.
- [ ] `validate_contracts.py`: every output OK and every `line_id` exists.
- [ ] API smoke test green; dashboard pages render during replay; `docker compose up` works.
- [ ] `reports/eval_report.md` and `docs/demo_script.md` (≤ 5 minutes, 5 slide scenarios, one honest miss).
- [ ] `pytest` green, including the "no feature touches a label column" test.
