# How the prediction agent works (plain English)

## The one-line version

Five minutes after a new incident's first error, the prediction agent rates how **severe** it is: **High**, **Medium** or
**Low**. It names the **risk pattern** (error spike, hardware fault, resource saturation, increasing latency, ...),
gives the reasons in words, and shows the **log lines** behind it. A separate hourly gauge
(Elevated / Guarded / Normal) gives a weak look ahead. It is an **early severity assessment** for triage. It does **not** forecast future
anomalies or failures (see "Does it predict the future?" below).

## Where it sits

```mermaid
flowchart LR
    P[Parser agent<br/>log lines → templates] --> A[Anomaly agent<br/>5-min windows → scores]
    A --> C[Correlation agent<br/>clues → links → incidents + root cause]
    C -->|incidents.json<br/>incident_lines.parquet| R[Prediction agent<br/>incident → High / Medium / Low + reasons]
    A -. starting-window scores .-> R
    R -. top 5 High only .-> L[LLM<br/>operator notes]
    R --> O[(risk_forecast.json<br/>prediction_metrics.json)]
```

It reads two outputs of the correlation agent and never changes either:

- `incidents.json`: one entry per incident, with its scope, timeline and root cause;
- `incident_lines.parquet`: which error lines belong to which incident.

It also reads the anomaly agent's window scores. Incidents can overlap in time (for example, two racks failing
separately), so every number is computed from the incident's **own** lines, not from everything logged at that time.

## Step by step

**1. Snapshot of the first 5 minutes (feature extraction).** For each incident, 17 numbers known 5 minutes after
its first error:

| Group | Features |
| --- | --- |
| The incident's own error lines in its first 5 minutes | error lines, FATAL lines, racks, midplanes, nodes, components, distinct message types, error locations |
| The 5-minute window it started in (from the anomaly agent) | anomaly score, anomaly yes/no, error rate, 4 spike measures (error, error-rate, rare-message, volume z-scores) |
| History before the incident | incidents in the last 24 h, minutes since the previous incident started |

Counts are put on a log scale, because a few huge incidents would otherwise dominate.

**2. What counts as "severe".** At least 10 labelled alert lines in the incident, roughly the biggest quarter of past
incidents.
The labels are used only to teach and to grade the model, never as an input.

**3. Try several models, tune them, keep the best.** 103 set-ups in total:

| Model | How it works | Settings tried (fine-tuning) |
| --- | --- | --- |
| **Rule (baseline)** | ranks by FATAL lines in the first 5 min; no learning | none |
| **Logistic regression** | a weighted sum of the standardised features, turned into a probability | regularisation strength C (0.03-3), class weighting (none or balanced) |
| **Gradient boosting** (scikit-learn `HistGradientBoostingClassifier`) | many small decision trees added one after another, each correcting the previous ones' errors | tree depth (2-4), learning rate (0.05, 0.1), trees (100, 250), min samples per leaf (10-40), L2 regularisation (0, 1) |
| **Random forest** | 300 independent decision trees, each on a random sample, that vote | tree depth (3, 5, unlimited), min samples per leaf (5-20), balanced class weights |

Techniques that keep the grading fair:

- **Time-ordered cross-validation** (`TimeSeriesSplit`, 5 folds) on the train+val period. Each fold trains on older
  incidents and is graded on the next, newer block, so nothing from the future leaks in.
- **Average precision** as the selection score: it rewards putting truly severe incidents at the top of the list,
  so false alarms near the top cost the most.
- **The test period is used once,** after everything is fixed. The final holdout (last 10 days) is a separate check.

**Winner: gradient boosting** with depth-2 trees, learning rate 0.05, 250 trees, at least 10 samples per leaf and L2
regularisation 1.0. Its cross-validated average precision was 0.71, against 0.69 for random forest, 0.64 for logistic
regression and 0.51 for the rule. The most important signals: FATAL lines, then nodes, racks and message types with
errors in the first 5 minutes.

**4. High / Medium / Low cut-offs that limit false alarms.**

- **High** = the score where, on the out-of-fold train+val ratings, at least **7 out of 10** High ratings were really
  severe.
- **Medium** = at least **4 out of 10**.
- If a target can't be reached, it falls back to the cut-off with the best F0.5 (precision counts twice as much as
  recall).
- The cut-offs are frozen before the test period is scored.

**5. Reasons ("drivers").**

- **Permutation importance:** shuffle one feature at a time and see how much the model gets worse. That finds which
  features matter.
- For each High or Medium incident, it lists up to 3 important features where the incident is in the worst 20% of past
  incidents, e.g. *"FATAL lines in the first 5 min: 630 (higher than 91% of past incidents)"*.
- A rank correlation (Spearman) decides whether "worse" means higher or lower for each feature.

**6. Names the risk pattern.** Each incident gets a pattern, matching the brief's examples. Patterns are rules over
first-5-minute facts, and every pattern that fires is listed with its reason:

| Pattern | Fires when (first 5 minutes) |
| --- | --- |
| **hardware fault** | first error from a hardware component, or a hardware message (parity, ECC, machine check, power module, ...) |
| **increasing latency (proxy)** | ≥ 3 timeout / retry lines |
| **resource saturation (proxy)** | ≥ 3 corrected memory / cache error lines |
| **restart churn** | ≥ 3 restart / reboot / shutdown lines |
| **error spike** | ≥ 10 FATAL lines, or an error spike z-score ≥ 3 |
| **mixed / low signal** | none of the above |

"Proxy" means BGL logs contain no latency or CPU / memory metrics, so the pattern is read from log messages instead.
These counts name the pattern but are **not model inputs**: adding them as features lowered the cross-validated
score, so selection left them out. Among the 189 High ratings: error spike 107, hardware fault 74, resource
saturation (proxy) 6, increasing latency (proxy) 2.

**7. Attaches evidence.** Every rating carries up to 5 real log lines (line id, time, rack, node, component, level,
message type, message), **only from the first 5 minutes**:

- the incident's first error;
- the correlation agent's root-cause line, if it was already visible by minute 5 (on BGL it always was);
- the first line of each early clue.

All 991 incidents have evidence, and every line id exists in the parsed logs.

**8. A "current system risk" gauge (forward-looking, weak).** Separately from the incident ratings, every hour it asks
*"will a new incident start in the next 60 minutes?"*:

- **Inputs, past only:** incidents in the last 24 h, how many of those were rated High, and minutes since the last
  incident. An incident counts only once its first 5 minutes are over.
- **Model:** logistic regression trained on train+val hours.
- **Levels:** **Elevated** = top 20% of train+val scores, **Guarded** = next 30%, **Normal** = the rest.

| Test (1,288 hours, 15% have a new incident within the hour) | |
| --- | --- |
| AUC | 0.64 |
| Elevated hours: chance of a new incident | 28.2% (**1.9×** the usual rate) |
| Normal hours: chance of a new incident | 10.3% (0.7×) |
| Holdout (258 hours) | AUC 0.58, weaker |

Read it as "the system has been busy lately, so more trouble is more likely". It is background context for the
dashboard, **never a reason to page anyone**. It is the only truly forward-looking piece, and it is weak, because BGL
failures mostly arrive without warning.

## How the LLM is used

**Purpose of the LLM:** turn the model's numbers into a short note an on-call operator can act on. The rating says
*how bad*, the drivers say *which numbers*, and the LLM note says in plain language *what is going on and what to
check first*. Concretely:

- it reads the raw first error message (e.g. "L2 dcache unit read return parity error") and names the likely problem
  ("L2 cache parity errors");
- it combines that with the drivers into one readable explanation of why the incident is rated High;
- it suggests 3 concrete first checks (which rack or node, which message type, what to watch for).

A template can only paste the fields in; the LLM's value is in interpreting the message text and writing it up
clearly.

**What it is not for:** the LLM never makes or changes the rating, never sees the labels, and is not used to decide
anything. The rating comes entirely from the model above, so the system works the same without a key; only the notes
become template text.

It writes a note for the 5 highest-scoring High incidents of the test period:

1. **What it receives:**
   - the incident id, start time, tier and score;
   - the 3 driver sentences and the risk patterns with their reasons;
   - the likely root-cause line from the correlation agent (time, rack, midplane, node, component, level, message
     type, line id, message cut to 160 characters), if visible by minute 5, otherwise the first error;
   - the first-5-minute numbers;
   - the message types seen in the first 5 minutes, with where they appeared.

   It gets **no labels and nothing from after minute 5**.
2. **What it returns:** JSON with a headline, what is happening, why it is rated High, and 3 things to check first.
   Anything that isn't valid JSON is thrown away and replaced by a template note.
3. **Model:** `gpt-oss-120b` on Cerebras, temperature 0, at most 1,500 output tokens.
   **Why temperature 0:** temperature controls randomness. Higher values (0.7-1.0) give more varied, creative
   wording, which suits brainstorming but not incident reports. At 0 the model sticks to its most likely wording,
   which here means:
   - **fewer made-up details:** the note stays close to the facts it was given (made-up numbers or causes are the
     main risk in an operator note);
   - **the same input gives the same note,** so results can be reproduced and reviewed;
   - **the cache stays meaningful:** a cached note is exactly what a fresh call would return;
   - **reliable JSON:** the reply parses into headline / explanation / steps far more often.

   The notes still read naturally at 0, because the variety comes from the different incidents, not from randomness.
4. **Cost control:**
   - at most **5 new calls per run** (`llm.caps.prediction_notes`);
   - replies are **cached on disk** by a hash of the prompt, so re-runs cost nothing;
   - tests switch the LLM off.

   A re-run with unchanged facts makes 0 new calls. Changing what goes into the prompt (as when risk patterns were
   added, or when the correlation agent changed) makes 5 new ones. So far: 20 calls in total, across 4 prompt
   versions.
5. **Without a key** (no `.env`), the same notes come from a fixed template, so the pipeline still works.

Example (incident INC-00845, system-wide, pattern "hardware fault", from the LLM):
> **High-risk incident INC-00845: L2 dcache parity error spike.** In the first five minutes, 630 FATAL lines were
> logged, affecting 511 nodes in 32 racks, triggered by a machine check interrupt (E341) reporting an L2 dcache read
> return parity error on node R03-M1-NF-C:J07-U01. Seven corrected memory/cache errors were also recorded.
> *Check first:* isolate node R03-M1-NF-C:J07-U01; verify L2 dcache parity on rack R03; review the corrected
> memory/cache errors and consider a hardware reset.

## Results (full BGL log, test = last 25% of the data, scored once)

| | Test (53 days, 234 incidents, 39% severe) | Holdout (last 10 days, 24 incidents) |
| --- | --- | --- |
| Ranking quality (AUC; 0.5 = coin flip) | **0.92** | 1.00 (small sample, see below) |
| Average precision (rule baseline: 0.70) | **0.87** | 1.00 |
| High ratings that were really severe | **93%** (56 of 60) | 100% (13 of 13) |
| False alarms from High | **4 in 53 days** | 0 in 10 days |
| Severe incidents rated High | 62% | 81% |
| Severe incidents rated High or Medium | 95% | 100% |

**How to read it:** **High means act now.** It is rarely wrong but doesn't catch every severe incident. **Medium means
watch.** Together with High it catches almost all severe incidents, at about 1.2 false alarms per day.

These results use the current correlation agent (clue linking). With the earlier window-grouping correlation agent,
the same method scored test AUC 0.85 and 84% High precision. Its incidents were larger, so "severe" meant 35+ alerts,
and the two runs are not directly comparable.

## Does it predict the future?

**Not really, and this is measured on every run** (`foresight_check` in `prediction_metrics.json`):

| Test period | |
| --- | --- |
| Severe incidents that were **already severe within their first 5 minutes** | **80 of 91** |
| Correct High ratings given to incidents already severe at rating time | 56 of 56 |
| AUC on incidents **not yet** severe at minute 5 (will they become severe?) | 0.63 (weak) |
| AUC for "will more alerts come after minute 5?" | 0.62 (weak) |

On BGL, failures mostly hit at full strength straight away. So the agent mostly **recognises quickly** how big an incident is, rather than seeing a failure coming. That
is still useful:

- it gives a severity call at minute 5, before the incident is fully understood;
- it ranks which of several open incidents to handle first;
- it attaches reasons and an operator note.

But it should be presented as **early severity triage**, not as forecasting future failures. Earlier tests by both
teams also found that forecasting new failures 30 minutes ahead is near chance on this dataset.

## Other honest notes

- **The simple rule is already strong** (test AUC 0.85). Labelled alerts are a subset of FATAL lines, so a high FATAL count
  and "severe" are linked by construction. The tuned model's gain is mainly a more reliable High tier.
- **Using the whole incident after it ends scores a bit higher (AUC 0.94)** but comes too late to help; it is kept
  only as a reference.
- **The holdout is small (24 incidents), and every severe one was already severe at minute 5,** so its perfect score
  says little. Treat it as a rough check.

## Files

| File | What's inside |
| --- | --- |
| `logpulse/prediction/features.py` | the 17 first-5-minute features per incident, from its own lines |
| `logpulse/prediction/prediction_agent.py` | models, tuning, cut-offs, drivers, LLM notes, evaluation |
| `logpulse/prediction/patterns.py` | risk-pattern rules and evidence lines |
| `logpulse/prediction/system_risk.py` | the hourly Elevated / Guarded / Normal gauge |
| `logpulse/prediction/node.py` | pipeline step (runs after correlation) |
| `out/prediction/risk_forecast.json` | one rating per incident: tier, score, risk pattern(s), drivers, evidence lines, note |
| `out/prediction/prediction_metrics.json` | all numbers above, model comparison, feature importance, foresight check, patterns per tier, gauge evaluation |
| `out/prediction/system_risk.json` | hourly gauge series, latest level, evaluation |
| `config/logpulse.yaml` → `prediction:`, `llm.caps.prediction_notes` | targets, cut-offs, tuning size, pattern thresholds, gauge horizon, LLM cap |
| `tests/test_prediction.py` | no label leakage, no look-ahead (features, patterns, evidence, root cause, gauge), only the incident's own lines, scores unchanged when every test-period label is removed, `incidents.json` untouched |
