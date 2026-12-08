# LogPulse correlation agent

Turns the anomaly agent's flagged windows into incidents: which errors belong together, where they started, how far
they spread, and the exact log line that started them.

## Files

| File | What it is |
|---|---|
| `correlation_agent.py` | the agent (`CorrelationAgent`, `CorrelationConfig`) |
| `node.py` | pipeline node: parser → anomaly → **correlation** → prediction |
| `show.py` | prints the summary, top incidents or one incident in full; CSV export |

## Inputs (from the anomaly agent and W1)

- `parsed_logs.parquet`: one row per log line, with `line_id`, `timestamp`, `resource` (node), `rack`, `service`,
  `severity_rank`, `event_id`, `event_template`, `message`.
- `anomaly_windows.parquet`: one row per window, with `window_start`, `window_end`, `classification`,
  `anomaly_score`.
- `splits.json`: the end of train becomes `baseline_until`, so rarity is computed without look-ahead.

## Run

It runs as part of the pipeline. Settings are in `config/logpulse.yaml` → `correlation:`.

```
python -m logpulse.correlation.show --out out_full                       # summary + top incidents
python -m logpulse.correlation.show --out out_full --incident INC-00056  # one incident in full
python -m logpulse.correlation.show --out out_full --csv incidents.csv   # open in Excel
```

From Python:

```python
from logpulse.correlation.correlation_agent import CorrelationAgent, CorrelationConfig
r = CorrelationAgent(CorrelationConfig(baseline_until="2005-11-05T...")).run(
    "parsed_logs.parquet", "anomaly_windows.parquet", "out/correlation")
```

## How it works

1. **Select** ERROR-or-worse lines inside windows classed `anomaly` or `early_warning`. The place is the midplane,
   or `SYSTEM` when there is no hardware location.
2. **Clues:** one event type on one midplane in one window.
3. **Links:** clues close in time (≤ 30 min gap) that share something:
   - a node, midplane or rack;
   - an event type;
   - a KERNEL → APP cascade within 5 min;
   - a storm window (errors on ≥ 10 midplanes in one window).
4. **Incidents:** connected clues. Chains longer than 6 hours are cut.
5. **Scope and root cause:** scope is node / midplane / rack / multi_rack / system_wide / system_service. The root
   cause is the earliest rare error (event type in ≤ 5% of **train-period** windows), with its `line_id`.
6. **Confidence and explanation:**
   - high if one rack started more than 60 s before the rest;
   - medium if 2-3 racks tied;
   - low if more tied, or if there is no location.

   Also `kind`, `fatal_events` and a one-line explanation.

## Changes made when integrating into LogPulse

- **Rarity without look-ahead:** event-type rarity is counted only over windows before `baseline_until` (the train
  end). Before, it was counted over the whole log, future included.
- **Link gap 15 → 30 min:** the anomaly agent flags burst windows on and off, so a 15-minute gap split one alert burst
  into several incidents in a row (1.46 incidents per burst on train). 30 minutes brings it to 1.21 without merging
  separate bursts, chosen on train only.
- **Storm link:** added, but rarely needed on BGL.
- **`incident_lines.parquet`:** maps every ERROR+ line in an incident (`line_id → incident_id`), for evidence lookups
  and evaluation.

## Outputs (`<out>/correlation/`)

`incidents.json` (one record per incident), `incident_lines.parquet`, `evidence_graph.json` (clues and links), and
`correlation_summary.json` (totals). Labels are never used.

## Results (full BGL log, labels used for scoring only)

- **Volume:** 883,778 error lines → 52,007 clues → 991 incidents in about 3 s.
- **Alert bursts:** 99.1% detected; 1.25 incidents per burst.
- **Root cause, against the earliest labelled alert in each incident:**
  - rack correct 96.1% (91.1% on multi-rack incidents);
  - event type correct 87.4%.
