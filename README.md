# LogPulse: predictive incident intelligence for BGL logs

Multi-agent log analysis for the Bosch LogPulse challenge, built on the
[Loghub BGL dataset](https://github.com/logpai/loghub) (Blue Gene/L supercomputer, 4.7M lines, Jun 2005 – Jan 2006).

```
raw BGL.log ─► Parser agent ─► bgl_structured.parquet ─► adapter ─► Anomaly agent ─► Correlation agent ─► incidents
               (Drain3)                                  (polars)   (robust statistics)  (linked clues)
```

| Stage | What it does | Main outputs |
|---|---|---|
| **Parser agent** (`logpulse/parser`) | Splits header fields, mines templates with Drain3, quarantines malformed lines, groups bursts, keeps labels separate from features. Picks train or infer mode on its own and checks its own output. | `bgl_structured.parquet`, `bgl_templates.csv`, `drain3_state.json`, `parse_summary.json` |
| **Adapter** (`logpulse/anomaly/adapter.py`) | Converts the parser output into the anomaly agent's schema in one vectorised step | `anomaly/parsed_logs.parquet` |
| **Anomaly agent** (`logpulse/anomaly`) | Whole-system time windows; robust z-scores (rolling median / MAD) on error counts, error rate and a rarity score; separates benign volume spikes from real anomalies; extracts evidence log lines | `anomaly_windows.parquet`, `anomaly_evidence.json`, `anomaly_summary.json` |
| **Correlation agent** (`logpulse/correlation`) | Groups error lines in flagged windows into clues (event type × midplane × window), links clues that are close in time **and** share a place or pattern, turns connected clues into incidents, classifies how far each spread, and picks the earliest rare error as root cause with its exact line number | `incidents.json`, `evidence_graph.json`, `correlation_summary.json` |

All agents are LangGraph nodes sharing one state (`logpulse/state.py`); `logpulse/pipeline.py` wires them together.

## Quick start

```bash
pip install -r requirements.txt

# bundled 2,000-line sample (parses, scores parser accuracy, detects anomalies)
python run_pipeline.py --log data/BGL_2k.log --out out_2k

# full dataset: download https://zenodo.org/records/8196385/files/BGL.zip?download=1 and unzip
python run_pipeline.py --log BGL.log --out out_full

# read the correlation agent's incidents (summary, top incidents, one incident in full, CSV)
python -m logpulse.correlation.show --out out_2k
python -m logpulse.correlation.show --out out_2k --incident INC-00009
python -m logpulse.correlation.show --out out_2k --csv incidents.csv

# honest evaluation of the anomaly agent's output
python evaluation/evaluate_windows.py --windows out_full/anomaly/anomaly_windows.parquet

# check incidents against the labelled alerts
python evaluation/evaluate_incidents.py --logs out_full/anomaly/parsed_logs.parquet \
    --incidents out_full/correlation/incidents.json

# tests
python -m pytest -q
```

Options: `--window 5m` (anomaly window size), `--mode auto|train|infer`, `--drain-state <path>` (reuse templates
so event IDs stay stable), `--csv` (also write a CSV copy).

## Seeing the output

`run_pipeline.py` prints a short report for each agent and writes everything under `--out`:

```
out_2k/
  bgl_structured.parquet, bgl_templates.csv, drain3_state.json, parse_summary.json   parser
  anomaly/anomaly_windows.parquet, anomaly_evidence.json, anomaly_summary.json       anomaly agent
  correlation/incidents.json, evidence_graph.json, correlation_summary.json          correlation agent
```

`python -m logpulse.correlation.show --out out_2k` prints the summary and the top incidents with their
explanations; `--incident INC-…` shows one incident in full with its raw root-cause line and timeline;
`--sort lines|midplanes|time`, `--scope system_wide` and `--csv file.csv` (opens in Excel) are also available.
The JSON files open in any editor (VS Code formats them with Shift+Alt+F).

## Results on the full BGL log

| | |
|---|---|
| Lines parsed | 4,747,647 (316 malformed, quarantined) |
| Templates | 646; **98.15%** grouping accuracy against Loghub's ground truth (2k sample) |
| Parser time | ~80 s |
| Adapter + anomaly agent | ~8 s |
| Labelled alert lines | 348,460 (7.3%) |
| FATAL lines that are labelled normal | 506,797 of 855,195 (59%): severity alone is not an anomaly signal |

**Anomaly detection (5-minute whole-system windows):** 14,351 windows; 1,604 `anomaly`, 284 `early_warning`,
1,820 benign volume spikes filtered out. Flagged windows cover **94.4%** of windows that contain labelled alerts
(52.7% precision).

## How the correlation agent works

Think of it as a detective connecting clues on a board.

1. **Clues.** Every ERROR-or-worse line inside a flagged window is grouped into a clue: one event type
   on one midplane in one window. Lines with no hardware location (system services such as MMCS) use the
   place `SYSTEM`.
2. **Links.** Two clues are connected when they are close in time (gap ≤ 15 min) **and** share something:

   | Link | Meaning |
   |---|---|
   | `same_node` / `same_midplane` | same place |
   | `same_rack` | different midplanes in one rack |
   | `same_event` | the same error appearing on other midplanes (spreading) |
   | `kernel_then_app` | a KERNEL error followed within 5 min by an APP error on the same midplane or rack |

   Linking is a sort-and-sweep per key, so the full log takes about 2 seconds.
3. **Incidents.** Connected clues become one incident. Chains longer than 6 hours are cut so a busy day
   cannot swallow everything. Each incident gets a **scope**: `node`, `midplane`, `rack`, `multi_rack`,
   `system_wide` (10+ midplanes) or `system_service`.
4. **Root cause.** The earliest clue whose event type is rare (seen in ≤ 5% of all windows) at ERROR or worse.
   It is reported with the exact `line_id` (the parser's `line_num`, so the raw line can be quoted) and the
   evidence behind the choice: whether it was the first event, how many seconds it came before the other
   event types, how rare it is, and its share of the incident's lines. Labels are never used.
5. **Confidence and explanation.** Confidence says how clearly one rack started first: **high** if one rack
   showed errors more than 60 s before any other, **medium** if 2–3 racks started within 60 s of each other,
   **low** if more did (or there is no hardware location). Each incident also gets `kind` (`anomaly` or
   `early_warning_only`), `fatal_events`, `racks_tied_for_first` and a one-line `explanation`, e.g.
   *Started on R20-M0 (KERNEL FATAL, line 226: 'data storage interrupt'); same error on 2 more midplanes within
   119s; followed by 32 other event types; system-wide, 12 midplanes; high confidence: R20 clearly first*.

**Results on the full log (1.8 s):** 883,788 error lines in flagged windows → 52,009 clues → 83,099 links →
**1,160 incidents** (342 single-node, 236 midplane, 6 rack, 152 multi-rack, 326 system-wide, 98 system-service).

| Check against labelled alerts | Result |
|---|---|
| Labelled alert episodes covered by an incident | 98.5% |
| Incidents containing labelled alerts | 67.6% |
| Root cause has the same event type as the first labelled alert | 83.2% |
| Single-node incidents: contain alerts / root cause matches | 93.6% / 91.2% |
| Labelled alert lines per real incident | 444 |

Confidence carries a modest signal: high-confidence root causes match the first labelled alert 85.6% of the
time (631 incidents), against 74.1% for medium (94) and 81.3% for low (435).

Most incidents without alerts are started by three repetitive, harmless message types:
`Can not get assembly information for node card` (DISCOVERY), `ciod Error ... No such file or directory`
and `ciod Error loading ... program image too big` (user job problems). Results move by only a point or two
when the link gap (5–30 min), rarity threshold (1–20%) or duration cap change.

### What the data does and does not support

We evaluated early prediction carefully (time-ordered split, only "quiet" windows with no alert in the
previous hour, compared with the base rate):

- **Detection works:** incidents are caught in the window where they start.
- **Advance prediction does not beat chance on BGL.** On the held-out final 20% of the timeline the anomaly score
  has ROC-AUC 0.50 for "an alert starts within 30 minutes"; an XGBoost / Random Forest early-warning model and a
  statistical risk score gave the same result. The `early_warning` class is a lower-severity tier of detection:
  62% of those windows already contain alerts.
- **Why:** 94% of alert onsets are system-wide (10+ midplanes start alerting in the same 10 minutes) and 91% of
  affected midplanes log nothing in the 30 minutes before. There is no precursor in the logs to learn from.

`evaluation/evaluate_windows.py` reproduces these numbers from the agent's own output.

## Project layout

```
logpulse/
  state.py                 shared LangGraph state
  pipeline.py              parser -> anomaly graph
  parser/parse_bgl.py      parsing pipeline (headers, Drain3, bursts, schema, exports)
  parser/parser_agent.py   ParserAgent (batch), StreamParser (one line at a time, for live replay), parser_node
  anomaly/adapter.py       vectorised conversion to the anomaly schema
  anomaly/anomaly_agent.py AnomalyAgent
  anomaly/schemas.py       anomaly request/result models
  anomaly/node.py          anomaly_node for the pipeline
  correlation/correlation_agent.py  CorrelationAgent (clues, links, incidents, root cause)
  correlation/node.py      correlation_node for the pipeline
  correlation/show.py      terminal viewer / CSV export for incidents
evaluation/evaluate_windows.py   detection vs prediction evaluation
evaluation/evaluate_incidents.py incidents vs labelled alerts
tests/test_pipeline.py           end-to-end tests on the sample
data/                            BGL_2k.log + Loghub ground-truth templates
run_pipeline.py                  command-line entry point
```
