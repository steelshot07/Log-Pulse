# Prediction agent: work summary and results

What was built for the LogPulse prediction agent, how it was tested, and how it performs in each scenario.
Background on how it works is in [PREDICTION_AGENT.md](PREDICTION_AGENT.md).

All numbers are from the full BGL log (`out_full`), with the current correlation agent (v2 with integration changes).

## 1. What the agent does

The pipeline order is parser → anomaly → correlation → **prediction**.

The prediction agent runs 5 minutes after an incident's first error and rates that incident **High / Medium / Low**
for "will this be severe?". Severe means at least 10 labelled alert lines, the 75th percentile of train incidents.

Each rating comes with:

- the top 3 reasons (drivers);
- a risk pattern;
- up to 5 real log lines as evidence;
- for the top 5 High incidents, a short operator note written by an LLM.

A separate hourly **system risk gauge** answers "will a new incident start in the next 60 minutes?".

## 2. What was done

### Building the agent

1. **Planned it around the correlation agent's output.** It reads `incidents.json` and `incident_lines.parquet` and
   never modifies either.
2. **Defined the target.** "Severe" is a fixed alert count taken from the train split only. Labels are used only as
   the target and for scoring; they are never a model input.
3. **Built the features.** There are 17 numbers known at minute 5, all from the incident's own lines:
   - error and FATAL lines, racks, midplanes, nodes, components, message types and error locations;
   - the anomaly agent's scores for the window the incident started in;
   - history: incidents in the last 24 h, and minutes since the last incident.
4. **Trained and tuned the models.** 103 configurations across four families: a rule (first-5-minute FATAL lines),
   logistic regression, gradient boosting and random forest. Each was scored with 5-fold **time-ordered**
   cross-validation on train+val, and the best was picked by average precision.
5. **Set the tiers to keep false alarms low.** High is the loosest cut-off with at least 70% out-of-fold precision,
   and Medium the same at 40%. Both are set on train+val only.

### Explanations and outputs

6. **Added explanations.**
   - Drivers come from permutation importance, each shown with a percentile against past incidents.
   - The risk patterns are: hardware fault, error spike, restart churn, increasing latency (proxy), resource
     saturation (proxy), and mixed.
   - Evidence lines come from the first 5 minutes only.
   - The correlation agent's root cause is shown only if it was already visible at minute 5.
7. **Added LLM operator notes.**
   - Model and provider: gpt-oss-120b on Cerebras, temperature 0, so the same facts give the same note.
   - The LLM gets only first-5-minute facts and no labels.
   - Notes are cached and capped at 5 new calls per run. About 20 calls have been used in total.
   - If the LLM is unavailable, a template note is used instead.
8. **Added the system risk gauge.** It is an hourly logistic regression on past-only signals, with three levels:
   Elevated, Guarded and Normal.
9. **Built in an honesty check (`foresight_check`).** Every run reports how many severe incidents were already
   severe at rating time. This separates "triage" from "forecast".

### Moving to the new correlation agent

10. **Switched to the v2 correlation agent.** The prediction agent was adapted to its incidents.
    - Correlation fixes:
      - event-type rarity now uses train data only, so there is no look-ahead;
      - the link gap went from 15 to 30 minutes, which reduces fragmentation;
      - a storm-window link was added;
      - a new `incident_lines.parquet` output maps each line to its incident.
    - On the prediction side, the features were rebuilt to use only each incident's own lines, because incidents
      can overlap in time.

### Tests and docs

11. **Tests (`tests/test_prediction.py`):**
    - no label is a feature;
    - features, patterns, evidence, root cause and the gauge use only the past;
    - the High cut-off meets its precision target;
    - the pipeline runs end to end on the 2k sample;
    - removing every test-period label changes no score;
    - `incidents.json` is untouched.

    The full suite of 26 tests passes.
12. **Docs:** `docs/PREDICTION_AGENT.md` explains the agent in plain English. Section 6 of `docs/DAY2_PLAN.md` holds
    the technical plan and results.

## 3. Results by scenario

**How to read the metrics:**

- **AUC** asks: if you pick one severe and one non-severe incident, how often does the severe one score higher?
  0.5 is a coin flip and 1.0 is perfect.
- **Precision** is the share of flagged incidents that were really severe. A high precision means few false alarms.
- **Recall** is the share of severe incidents that were flagged. A high recall means few misses.

### Scenario A: early severity triage (the main job)

*"An incident started 5 minutes ago. Is it a serious one?"*

| Split | Incidents | Severe | AUC | Avg precision | High: precision / recall | High: false alarms | High+Medium: precision / recall |
|---|---|---|---|---|---|---|---|
| Train+val (out-of-fold) | 630 | 22% | 0.87 | 0.68 | 70% / 55% | 0.26 / day | 40% / 92% |
| **Test (53 days)** | 234 | 39% | **0.92** | **0.87** | **93% / 62%** (56 of 60) | **4 in 53 days** | 58% / 95% |
| Holdout (last 10 days) | 24 | 67% | 1.00 | 1.00 | 100% / 81% | 0 | 76% / 100% |

- **The metric that matters is High precision.** High pages someone, so false alarms are the main cost. Medium is a
  "watch" tier, where recall matters more.
- **The holdout is too small to trust on its own.** It has only 24 incidents, and every severe one was already severe
  at minute 5.

**Model comparison** (same first-5-minute features):

| Model | CV avg precision | Test AUC | Test avg precision |
|---|---|---|---|
| Rule (FATAL lines in the first 5 min) | 0.51 | 0.85 | 0.70 |
| Logistic regression | 0.64 | 0.87 | 0.79 |
| **Gradient boosting (chosen)** | **0.71** | **0.92** | **0.87** |
| Random forest | 0.69 | 0.92 | 0.86 |
| Reference: gradient boosting on the *whole* incident, known only after it ends | 0.74 | 0.94 | 0.86 |

The chosen model is gradient boosting with depth 2, learning rate 0.05, 250 trees, at least 10 samples per leaf and
L2 regularisation 1.0. Rating at minute 5 is almost as good as waiting for the incident to end (AUC 0.92 against
0.94).

The earlier run on the v1 correlation agent scored test AUC 0.85 and 84% High precision. Its incidents were larger,
so "severe" meant 35+ alerts there, and the two runs are not directly comparable.

### Scenario B: will a quiet start turn severe? (a true forecast)

*"This incident is not severe yet at minute 5. Will it become severe?"*

| Test split | Result |
|---|---|
| Severe incidents already severe within their first 5 minutes | **80 of 91** |
| Severe incidents that only became severe later | 11 |
| AUC on incidents not yet severe at minute 5 | 0.63 (weak) |
| AUC for "will more alerts come after minute 5?" | 0.62 (weak) |
| High tier on the not-yet-severe incidents | 0% precision, 0% recall |
| High+Medium on the not-yet-severe incidents | 10% precision, 64% recall |

- **Recall is what matters here:** catching the few that escalate.
- **Medium catches about two thirds of them, but with many false alarms.**
- **Every correct High rating (56 of 56) went to an incident that was already severe.**

### Scenario C: will a new incident start soon? (system risk gauge)

*"Nothing is happening right now. Will a new incident start in the next 60 minutes?"*

| Split | Hours | Base rate | AUC | Elevated hours: incident rate (lift) | Normal hours: incident rate (lift) |
|---|---|---|---|---|---|
| Test | 1,288 | 14.9% | 0.64 | 28.2% (1.9×) | 10.3% (0.7×) |
| Holdout | 258 | 8.1% | 0.58 | 8.3% (1.0×) | 7.2% (0.9×) |

- **Lift is what matters here:** how much more likely an incident is in Elevated hours.
- **The lift does not hold up on the holdout.** The gauge is background context only and never pages anyone.

### Scenario D: will an alert start in the next 30 minutes? (onset forecast)

*Measured earlier by the anomaly agent's evaluation, `evaluation/evaluate_windows.py`.*

| Held-out final 20% of the timeline | AUC |
|---|---|
| Anomaly score, "alert within 30 minutes", from quiet windows only | 0.50 |
| XGBoost / random forest early-warning model, and a statistical risk score | about 0.50 |

## 4. Why forecasting scores low: the data has almost no warning signal

The low forecast scores in scenarios B–D come mainly from the BGL data, not
from the model.

**The evidence:**

- **94% of alert onsets are system-wide.** Ten or more midplanes start alerting in the same 10 minutes.
- **91% of affected midplanes log nothing in the 30 minutes before** an alert starts. There is no build-up to learn
  from.
- **80 of 91 severe test incidents were already severe in their first 5 minutes.** Failures arrive at full strength.
- **Different models hit the same ceiling.** Logistic regression, gradient boosting, random forest, XGBoost and a
  statistical score all land near chance on onset forecasting. When very different models fail the same way, the
  limit is usually the data.
- **The same models do well when the signal exists.** Severity triage reaches AUC 0.92, so the method itself works.

**The caveat:** this shows that *the log messages* contain no usable warning, not that failures are unpredictable.

- BGL has only log lines. It has no hardware sensors (temperature, voltage, fan speed, memory error counters over
  time) and no job or load data.
- Many of BGL's labelled failures are hardware faults, and those often show up first in such telemetry.
- Two of our patterns, "increasing latency" and "resource saturation", are only text-based proxies for this reason.

**Fair summary for presenting:**

- *Severity triage:* "The agent rates a new incident within 5 minutes of its first error: 93% of High ratings were
  severe, with 4 false alarms in 53 days of test data."
- *Forecasting:* "Forecasting failures before they appear is near chance on BGL, because the logs show no warning
  before most failures. With sensor or workload data, the same pipeline could be retrained for real forecasting."

## 5. Files

| File | Purpose |
|---|---|
| `logpulse/prediction/features.py` | first-5-minute features from each incident's own lines |
| `logpulse/prediction/prediction_agent.py` | model tuning, tiers, drivers, LLM notes, evaluation |
| `logpulse/prediction/patterns.py` | risk patterns and evidence lines |
| `logpulse/prediction/system_risk.py` | hourly system risk gauge |
| `logpulse/prediction/node.py` | pipeline node |
| `config/logpulse.yaml` → `prediction:` | settings (target quantile, precision targets, LLM cap) |
| `tests/test_prediction.py` | leakage, look-ahead and end-to-end tests |
| `out_full/prediction/` | `risk_forecast.json`, `prediction_metrics.json`, `system_risk.json` |
