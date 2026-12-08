# LogPulse: predictive incident intelligence for BGL logs

Multi-agent log analysis for the Bosch LogPulse challenge, built on the
[Loghub BGL dataset](https://github.com/logpai/loghub) (Blue Gene/L supercomputer, 4.7M lines, Jun 2005 – Jan 2006).

```
raw BGL.log ─► Parser agent ─► bgl_structured.parquet ─► adapter ─► Anomaly agent ─► anomaly windows + evidence
               (Drain3)                                  (polars)   (robust statistics)
```

| Stage | What it does | Main outputs |
|---|---|---|
| **Parser agent** (`logpulse/parser`) | Splits header fields, mines templates with Drain3, quarantines malformed lines, groups bursts, keeps labels separate from features. Picks train or infer mode on its own and checks its own output. | `bgl_structured.parquet`, `bgl_templates.csv`, `drain3_state.json`, `parse_summary.json` |
| **Adapter** (`logpulse/anomaly/adapter.py`) | Converts the parser output into the anomaly agent's schema in one vectorised step | `anomaly/parsed_logs.parquet` |
| **Anomaly agent** (`logpulse/anomaly`) | Whole-system time windows; robust z-scores (rolling median / MAD) on error counts, error rate and a rarity score; separates benign volume spikes from real anomalies; extracts evidence log lines | `anomaly_windows.parquet`, `anomaly_evidence.json`, `anomaly_summary.json` |

Both agents are LangGraph nodes sharing one state (`logpulse/state.py`); `logpulse/pipeline.py` wires them together.

## Quick start

```bash
pip install -r requirements.txt

# bundled 2,000-line sample (parses, scores parser accuracy, detects anomalies)
python run_pipeline.py --log data/BGL_2k.log --out out_2k

# full dataset: download https://zenodo.org/records/8196385/files/BGL.zip?download=1 and unzip
python run_pipeline.py --log BGL.log --out out_full

# honest evaluation of the anomaly agent's output
python evaluation/evaluate_windows.py --windows out_full/anomaly/anomaly_windows.parquet

# tests
python -m pytest -q
```

Options: `--window 5m` (anomaly window size), `--mode auto|train|infer`, `--drain-state <path>` (reuse templates
so event IDs stay stable), `--csv` (also write a CSV copy).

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
evaluation/evaluate_windows.py   detection vs prediction evaluation
tests/test_pipeline.py           end-to-end tests on the sample
data/                            BGL_2k.log + Loghub ground-truth templates
run_pipeline.py                  command-line entry point
```
