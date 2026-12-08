# LogPulse: predictive incident intelligence for BGL logs

Multi-agent log analysis for the Bosch LogPulse challenge, built on the
[Loghub BGL dataset](https://github.com/logpai/loghub) (Blue Gene/L supercomputer, 4.7M lines, Jun 2005 – Jan 2006).

Four agents run in order: **parser → anomaly → correlation → prediction**. Each one is a
[LangGraph](https://github.com/langchain-ai/langgraph) node that reads and writes one shared state
(`logpulse/state.py`), and `logpulse/pipeline.py` connects them. A fifth, the **advisor agent**, turns one incident into
actionable, evidence-cited recommendations on demand, from the dashboard.

```mermaid
flowchart LR
    LOG[("raw BGL.log")] --> P

    subgraph P["1. Parser agent"]
        P1["split header fields"] --> P2["Drain3 templates"] --> P3["group bursts,<br/>quarantine bad lines"]
    end

    P -->|"bgl_structured.parquet"| A

    subgraph A["2. Anomaly agent + W1 foundation"]
        A1["adapter"] --> A2["5-min windows,<br/>robust z-scores"] --> A3["anomaly / early_warning /<br/>benign spike"]
        A2 --> A4["time splits, keyword flags,<br/>rack + midplane anomalies"]
    end

    A -->|"anomaly_windows.parquet<br/>parsed_logs.parquet<br/>splits.json"| C

    subgraph C["3. Correlation agent"]
        C1["clues:<br/>event × midplane × window"] --> C2["links: same place, same event,<br/>kernel→app, storm window"] --> C3["incidents + root cause<br/>+ confidence"]
    end

    C -->|"incidents.json<br/>incident_lines.parquet"| R

    subgraph R["4. Prediction agent"]
        R1["first-5-minute features"] --> R2["tuned gradient boosting"] --> R3["High / Medium / Low<br/>+ drivers + evidence"]
        R3 --> R4["LLM operator note<br/>(top 5 High only)"]
        R5["hourly system risk gauge"]
    end

    R --> OUT[("risk_forecast.json<br/>system_risk.json")]
    OUT -.->|"one incident as JSON,<br/>on click"| ADV["5. Advisor agent<br/>Cerebras LLM → next best actions<br/>+ confidence, impact, recovery"]
```

## How to run

All commands run from the repo folder (`new_repo/`). The full log goes in `data/BGL.log`
(download https://zenodo.org/records/8196385/files/BGL.zip?download=1 and unzip it there).

### 1. Set up (once)

```powershell
python -m venv .venv
.venv\Scripts\activate            # bash: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Every new terminal

```powershell
cd <path>\new_repo                 # the folder with run_pipeline.py and dashboard/
.venv\Scripts\activate             # skip if the prompt already shows (.venv)
$env:PYTHONIOENCODING="utf-8"; $env:PYTHONPATH="."
```

In bash: `export PYTHONIOENCODING=utf-8 PYTHONPATH=.`

### 3. Run the full pipeline

```powershell
python run_pipeline.py --log data/BGL.log --out out_full
```

- **What it does:** parser → anomaly + W1 → correlation → prediction on all 4.7M lines, in about 4–5 minutes.
- **What it prints:** a short report for each agent.
- **Where it writes:** everything goes under `out_full/`, which the dashboard reads by default.
- **To keep the current results,** write to another folder, e.g. `--out out_run`, and pick that folder in the
  dashboard's sidebar.

### 4. Run the dashboard

```powershell
python -m streamlit run dashboard/app.py --server.port 8502
```

Open http://localhost:8502 and stop it with Ctrl+C. Any free port works; 8501 is Streamlit's default.

**Running the pipeline from the dashboard:** the **▶ Run pipeline** tab does the same full run in the background,
writing to `out_run` (it never overwrites `out_full`). It shows each stage's results as soon as that stage finishes.
**View this run in all tabs** then switches the dashboard to the new results.

### Other commands

```powershell
# quick smoke test on the bundled 2,000-line sample (too small for meaningful prediction numbers)
python run_pipeline.py --log data/BGL_2k.log --out out_2k

# browse incidents (summary, one incident in full, CSV export)
python -m logpulse.correlation.show --out out_full
python -m logpulse.correlation.show --out out_full --incident INC-00056
python -m logpulse.correlation.show --out out_full --csv incidents.csv

# evaluate the anomaly agent's windows
python evaluation/evaluate_windows.py --windows out_full/anomaly/anomaly_windows.parquet

# tests (the LLM is switched off in tests)
python -m pytest -q
```

### LLM (optional)

Put `LLM_PROVIDER=cerebras` and `CEREBRAS_API_KEY=...` in the environment or in a `.env` file in the repo root.
`.env` is git-ignored; never commit it. Without a key everything still runs:

- the prediction notes fall back to templates;
- the advisor falls back to a rule-based plan.

To make a pipeline run use no LLM at all, set `$env:LLM_PROVIDER="none"` first.

**The dashboard** (`dashboard/app.py`) reads the files the pipeline wrote (`out_full/` by default; change it in the
sidebar). It has one tab per stage:

| Tab | Shows |
|---|---|
| Overview | pipeline diagram, headline results, time splits |
| 1 · Data load & parser | raw lines, a parsed sample, levels, components, top templates, label facts |
| 2 · Anomaly + W1 | windows per day against labelled-alert windows, detection metrics, top evidence, rack anomaly events |
| 3 · Correlation | scopes, link types, a live evaluation against labels, an incident explorer with root cause and timeline |
| 4 · Prediction | metrics by split, tiers, drivers, model comparison, a rating explorer with evidence and LLM notes, the system risk gauge |
| 5 · Advisor | pick an incident; its JSON goes to the advisor on click; next best actions with cited log lines, confidence, impact, recovery; follow-up questions about that incident |
| Scenarios & limits | each prediction scenario with the metric that matters, a live foresight check, why forecasting is weak, what the LLM does |
| ▶ Run pipeline | runs the full log in the background and shows each stage's output as it completes |

**Pipeline options:**

- `--window 5m`: the anomaly window size.
- `--mode auto|train|infer`: the Drain3 mode.
- `--drain-state <path>`: reuse saved templates, so event IDs stay stable across runs.
- `--csv`: also write a CSV copy of the parsed log.

All other settings are in `config/logpulse.yaml`.

## How data moves through the pipeline

```mermaid
sequenceDiagram
    participant S as Shared state
    participant P as Parser
    participant A as Anomaly + W1
    participant C as Correlation
    participant R as Prediction
    S->>P: log_path, output_dir
    P->>S: parsed_path, templates_path, drain_state_path, parse_summary
    S->>A: parsed_path
    A->>S: anomaly_input_path, windows_parquet_path, splits_path,<br/>template_flags_path, anomaly_events_path
    S->>C: anomaly_input_path, windows_parquet_path, splits_path
    C->>S: incidents_path, incident_lines_path, evidence_graph_path
    S->>R: incidents_path, incident_lines_path, windows, splits, flags
    R->>S: risk_forecast_path, prediction_metrics_path, system_risk_path
```

### Labels are kept out of every model

The BGL alert labels are never a model input.

- The parser stores them in separate columns.
- Later agents use them only to **define targets** and to **score results**.
- The timeline is split by time into **train / val / test**, with a 60-minute purge gap between splits. The last
  10 days of test are a **holdout**.
- Every threshold and model choice is made on train+val; test and holdout are only scored.
- Tests check that removing all test-period labels changes no prediction.

## 1. Parser agent (`logpulse/parser`)

The parser turns raw log lines into a typed table.

- **Header fields:** it splits each line into time, node, rack, component and level.
- **Templates:** it mines message templates with Drain3, for example `instruction cache parity error corrected`.
- **Bad lines:** malformed lines are quarantined rather than dropped silently.
- **Bursts:** repeated lines are grouped into bursts.
- **Modes:** it picks train or infer mode on its own and checks its own output.

**Outputs:** `bgl_structured.parquet`, `bgl_templates.csv`, `drain3_state.json`, `parse_summary.json`.

| Full BGL log | |
|---|---|
| Lines parsed | 4,747,647 (316 malformed, quarantined) |
| Templates | 646 |
| Template grouping accuracy | **98.15%** against Loghub's ground truth (2k sample) |
| Time | about 80 s |

## 2. Anomaly agent and W1 foundation (`logpulse/anomaly`)

**What the anomaly agent does:**

- An adapter converts the parser output into the agent's schema.
- The agent cuts the whole system's log into 5-minute windows.
- It scores each window with robust z-scores (rolling median / MAD) on error count, error rate, rare messages and
  volume. Baselines come from the train split only.
- It labels each window `anomaly`, `early_warning` or `benign volume spike`, and attaches evidence lines.

**What the W1 foundation adds** (`foundation.py`, `entity.py`):

- **`splits.json`:** the chronological splits used by every agent.
- **`template_flags.parquet`:** keyword flags per template (corrected error, timeout/retry, restart). These feed proxy
  signals for memory pressure, latency and restarts.
- **`entity_windows.parquet` and `anomaly_events.parquet`:** the same scoring per rack and per midplane, so an anomaly
  says **where** as well as **when**.
- **`onsets.parquet`:** alert-burst starts. These are labels, used for evaluation only.

| Full BGL log | |
|---|---|
| Windows | 14,351 |
| Flagged windows | 1,603 `anomaly` + 284 `early_warning` |
| Benign volume spikes filtered out | 1,813 |
| Windows with labelled alerts that were flagged | **94.4%** (52.7% precision) |
| Rack / midplane anomaly events | 20,003 |
| Time | about 8 s |

**FATAL does not mean alert.** 59% of FATAL lines are labelled normal, so severity alone is not an anomaly signal.

## 3. Correlation agent (`logpulse/correlation`)

The correlation agent turns flagged windows into **incidents**. It works out which errors belong together, where they
started, how far they spread, and which exact log line started them. It is the teammate's v2 agent, with three
integration changes, listed below.

```mermaid
flowchart LR
    E["ERROR+ lines in<br/>flagged windows"] --> CL["clues<br/>(event type × midplane × window)"]
    CL --> LK{"close in time (≤ 30 min)<br/>AND share something?"}
    LK -->|"same node / midplane / rack<br/>same event elsewhere<br/>kernel → app within 5 min<br/>same storm window"| UF["union-find<br/>(chains cut at 6 h)"]
    UF --> INC["incident"]
    INC --> RC["root cause = earliest rare error<br/>(≤ 5% of train windows)"]
    INC --> SC["scope: node … system_wide"]
    RC --> CF["confidence: did one rack<br/>start > 60 s before the rest?"]
```

**Changes made when integrating it:**

- **Rarity without look-ahead.** How rare an event type is now counts only train-period windows. Before, it was
  counted over the whole log, future included.
- **Less fragmentation.** The link gap went from 15 to 30 minutes, chosen on train. This lowers incidents per alert
  burst from 1.46 to 1.25.
- **New links and outputs.**
  - A storm-window link was added.
  - A new `incident_lines.parquet` maps every line to its incident.

**Outputs:** `incidents.json`, `incident_lines.parquet`, `evidence_graph.json`, `correlation_summary.json`.

| Full BGL log (labels used for scoring only) | |
|---|---|
| Error lines → clues → incidents | 883,778 → 52,007 → **991** (in about 3 s) |
| Scope | 300 node, 182 midplane, 6 rack, 136 multi-rack, 279 system-wide, 88 system service |
| Alert bursts detected | 99.1% |
| Root-cause rack correct | **96.1%** (91.1% on multi-rack incidents) |
| Root-cause event type correct | **87.4%** |

Details: [logpulse/correlation/README.md](logpulse/correlation/README.md).

## 4. Prediction agent (`logpulse/prediction`)

Five minutes after an incident's first error, the prediction agent rates it **High / Medium / Low** for "will this be
severe?". Severe means at least 10 labelled alert lines, the top quarter of train incidents. Each rating comes with
the reasons, a risk pattern, real log lines as evidence and, for the top High incidents, a short operator note.

```mermaid
flowchart TD
    I["incident<br/>(incidents.json + its own lines)"] --> F["17 features known at minute 5:<br/>own error / FATAL lines, racks, nodes, message types,<br/>starting window's anomaly scores, recent history"]
    F --> M["gradient boosting<br/>(best of 103 configurations,<br/>time-ordered 5-fold CV)"]
    M --> S["risk score"]
    S --> T{"tier cut-offs<br/>(set on train+val)"}
    T -->|"out-of-fold precision ≥ 70%"| H["High: act now"]
    T -->|"≥ 40%"| MD["Medium: watch"]
    T --> L["Low"]
    H --> X["drivers + risk pattern +<br/>≤ 5 evidence lines"]
    MD --> X
    L --> X
    H -->|"top 5 only, cached, temperature 0"| LLM["LLM operator note<br/>(template if no key)"]
    G["hourly past-only signals"] --> GR["system risk gauge:<br/>Elevated / Guarded / Normal"]
```

**How it works:**

- **Models compared:** a FATAL-count rule, logistic regression, gradient boosting and random forest, each with a
  hyper-parameter grid.
- **Selection:** average precision on time-ordered cross-validation. The winner is gradient boosting with depth 2,
  learning rate 0.05 and 250 trees.
- **Tiers:** set for few false alarms. High = at least 70% precision out-of-fold, Medium = at least 40%.
- **Explanations:**
  - drivers from permutation importance, for example *"FATAL lines in first 5 min: 630, higher than 91% of past
    incidents"*;
  - risk patterns: hardware fault, error spike, restart churn, increasing latency (proxy), resource saturation (proxy);
  - evidence lines from the first 5 minutes only.
- **The LLM** (gpt-oss-120b on Cerebras) **only writes notes.** It never decides a rating. It gets first-5-minute
  facts and no labels, and runs at temperature 0. Calls are cached and capped at 5 per run.
- **System risk gauge:** an hourly logistic regression on past-only signals, asking "new incident in the next
  60 min?". It is context only.

**Outputs:** `risk_forecast.json` (one rating per incident), `prediction_metrics.json`, `system_risk.json`.

### Results (full BGL log)

| Scenario | Question | Test result |
|---|---|---|
| **Early severity triage** (main job) | Is this new incident a serious one? | **AUC 0.92**; High ratings 93% correct (56 of 60), **4 false alarms in 53 days**, 62% of severe incidents caught; High+Medium catches 95% |
| Escalation | Not severe at minute 5: will it become severe? | AUC 0.63 (weak) |
| System risk gauge | Will a new incident start within 60 min? | AUC 0.64 on test, 1.9× lift in Elevated hours; 0.58 on holdout |
| Onset forecast | Will an alert start within 30 min? | AUC 0.50 (chance) |

| Model (first-5-minute features) | Test AUC | Test avg precision |
|---|---|---|
| Rule: FATAL lines | 0.85 | 0.70 |
| Logistic regression | 0.87 | 0.79 |
| **Gradient boosting (chosen)** | **0.92** | **0.87** |
| Random forest | 0.92 | 0.86 |

**On forecasting:** the prediction agent is **early severity triage, not a forecast of future failures**. On BGL:

- 94% of alert onsets hit 10+ midplanes in the same 10 minutes;
- 91% of affected midplanes log nothing in the 30 minutes before;
- 80 of 91 severe test incidents were already severe within their first 5 minutes.

The logs carry almost no warning before failures. Five different model types land near chance on forecasting, while
the same method scores AUC 0.92 on triage. BGL has no sensor or workload data. With such data, the same pipeline
could be retrained for true forecasting.

More detail:

- [docs/PREDICTION_AGENT.md](docs/PREDICTION_AGENT.md): plain-English explainer.
- [docs/PREDICTION_AGENT_REPORT.md](docs/PREDICTION_AGENT_REPORT.md): work summary and results by scenario.
- [docs/DAY2_PLAN.md](docs/DAY2_PLAN.md): full technical plan.

## 5. Advisor agent (`logpulse/advisor`)

The advisor answers *"what should I do about this incident?"* for one incident at a time, only when asked. It's built
into the dashboard: in the rating explorer of the Prediction tab, and in the Advisor tab.

1. **Incident packet.** It builds one JSON object for the selected incident:
   - from correlation: scope, racks, root-cause line, first message types;
   - from prediction: tier, score, drivers, risk patterns, evidence lines;
   - the list of line IDs it may cite.

   No labels are included.
2. **One fresh LLM call per click.** The packet goes to Cerebras (gpt-oss-120b, temperature 0) with a prompt for
   next best actions. Nothing is precomputed or cached. A per-server-run cap in `config/logpulse.yaml` protects the
   budget.
3. **Structured answer.** For each step:
   - action type: restart a service, isolate a node card, clear or resubmit jobs, inspect hardware, check the file
     system or network, monitor, or escalate;
   - target, why, cited log lines, impact, expected recovery time and confidence.

   Plus an overall confidence with its reason, the impact if nothing is done, and what to watch next.
4. **Checked in code:**
   - citations that are not in the incident are removed and reported;
   - unknown action types and confidence values are corrected.
5. **Follow-up questions** ("Why is this High?", "What should I check first?") are answered about the same
   incident, with cited lines.
6. **Recommend-only.** No code path executes an action; a test enforces this. Without a key, or once the cap is
   reached, it returns a rule-based plan, clearly marked.

```python
from logpulse.advisor.agent import AdvisorAgent
adv = AdvisorAgent("out_full")
packet = adv.packet("INC-00845")
plan = adv.recommend(packet)                        # actions, confidence, impact, recovery, cited line_ids
answer = adv.ask(packet, "Why is this incident High?")
```

## Project layout

```
config/logpulse.yaml             all settings (windows, splits, correlation, prediction, LLM caps)
logpulse/
  state.py                       shared LangGraph state
  pipeline.py                    parser -> anomaly -> correlation -> prediction graph
  config.py, contracts.py        config loader, data contracts
  llm.py                         cached, capped LLM client (returns None without a key)
  parser/                        ParserAgent, StreamParser, Drain3 parsing
  anomaly/                       adapter, AnomalyAgent, W1 foundation (splits, flags, rack/midplane anomalies)
  correlation/                   CorrelationAgent, node, show.py viewer
  prediction/                    features, PredictionAgent, patterns, system risk gauge, node
  advisor/agent.py               AdvisorAgent: incident packet, on-demand recommendations, follow-up questions
dashboard/app.py                 Streamlit dashboard (one tab per agent, advisor, run pipeline)
dashboard/data.py, run_panel.py  cached loaders and live evaluations; background pipeline runner
evaluation/evaluate_windows.py   anomaly detection vs prediction evaluation
tests/                           pipeline, foundation, correlation, prediction and advisor tests
docs/                            plan, prediction explainer and report
data/                            BGL_2k.log + Loghub ground-truth templates
run_pipeline.py                  command-line entry point
```
