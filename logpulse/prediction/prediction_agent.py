"""
prediction_agent.py - rates every correlation incident High / Medium / Low: "will this incident turn severe?"

How it works (see docs/PREDICTION_AGENT.md for the plain-English version):

  1. FEATURES  one row per incident from what is known 5 minutes after it starts (features.py, EARLY set).
  2. TARGET    severe = labelled_alerts >= the 75th percentile of train incidents. Labels are used for this only.
  3. TUNE      four model families (rule, logistic regression, gradient boosting, random forest) x a hyper-parameter
               grid, scored by time-ordered cross-validation on train+val (each fold trains on the past, scores the
               future). Metric: average precision (rewards ranking severe incidents first, punishes false alarms).
  4. CHOOSE    the best family + settings by CV average precision; refit on all of train+val.
  5. TIERS     High = strictest cut-off whose out-of-fold precision >= high_precision_target (few false alarms);
               Medium = same for medium_precision_target. Chosen on train+val only.
  6. EVALUATE  once on test and on holdout (the last 20% of test): AUC, average precision, precision / recall /
               false alarms per day of each tier, against the rule baseline and the whole-incident reference model.
  7. EXPLAIN   per incident: the top features that pushed its score up ("drivers"), and for the top High incidents
               of the test period an operator note (LLM when a key is configured, cached and capped; template otherwise).

Writes <out>/prediction/risk_forecast.json and prediction_metrics.json. Never edits incidents.json.
"""

from __future__ import annotations

import json
import time
from itertools import product
from pathlib import Path
from typing import Any, Callable

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from logpulse import llm
from logpulse.prediction.features import EARLY_FEATURES, FULL_FEATURES, LABEL_COLS, LABELS, build_table, load_incidents
from logpulse.prediction.patterns import early_root, evidence_ids, first_window_timeline, risk_patterns
from logpulse.prediction.system_risk import system_risk

TIERS = ("High", "Medium", "Low")


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #

def _signed_log(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


class RuleModel:
    """Baseline: rank by one feature (FATAL lines in the first window). No learning."""

    def __init__(self, column: int):
        self.column = column

    def fit(self, X, y):  # noqa: ARG002
        return self

    def predict_proba(self, X):
        s = X[:, self.column]
        s = (s - s.min()) / (np.ptp(s) or 1.0)
        return np.column_stack([1 - s, s])


def candidates(features: list[str], tuning: str) -> list[tuple[str, dict[str, Any], Callable[[], Any]]]:
    quick = tuning == "quick"
    out: list[tuple[str, dict[str, Any], Callable[[], Any]]] = []
    rule_col = features.index("e_fatal") if "e_fatal" in features else features.index("f_fatal")
    out.append(("rule", {"feature": features[rule_col]}, lambda: RuleModel(rule_col)))
    for C, cw in product([0.1, 1.0] if quick else [0.03, 0.1, 0.3, 1.0, 3.0], [None, "balanced"]):
        out.append(("logistic_regression", {"C": C, "class_weight": cw},
                    lambda C=C, cw=cw: make_pipeline(StandardScaler(),
                                                     LogisticRegression(C=C, class_weight=cw, max_iter=5000))))
    hgb = (product([2, 3], [0.1], [100], [10, 20], [0.0]) if quick else
           product([2, 3, 4], [0.05, 0.1], [100, 250], [10, 20, 40], [0.0, 1.0]))
    for d, lr, it, leaf, l2 in hgb:
        out.append(("gradient_boosting", {"max_depth": d, "learning_rate": lr, "max_iter": it,
                                          "min_samples_leaf": leaf, "l2_regularization": l2},
                    lambda d=d, lr=lr, it=it, leaf=leaf, l2=l2: HistGradientBoostingClassifier(
                        max_depth=d, learning_rate=lr, max_iter=it, min_samples_leaf=leaf,
                        l2_regularization=l2, early_stopping=False, random_state=0)))
    rf = product([5], [5, 20]) if quick else product([3, 5, None], [5, 10, 20])
    for d, leaf in rf:
        out.append(("random_forest", {"n_estimators": 300, "max_depth": d, "min_samples_leaf": leaf},
                    lambda d=d, leaf=leaf: RandomForestClassifier(n_estimators=300, max_depth=d, min_samples_leaf=leaf,
                                                                  class_weight="balanced_subsample",
                                                                  random_state=0, n_jobs=1)))
    return out


def cross_validate(make: Callable[[], Any], X: np.ndarray, y: np.ndarray, folds: int) -> tuple[float, float, np.ndarray]:
    """Time-ordered CV: train on the past, score the next block. Returns mean AP, mean AUC, out-of-fold scores."""
    oof = np.full(len(y), np.nan)
    aps, aucs = [], []
    for tr, te in TimeSeriesSplit(n_splits=folds).split(X):
        if len(np.unique(y[tr])) < 2:
            continue
        p = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        oof[te] = p
        if 0 < y[te].sum() < len(te):
            aps.append(average_precision_score(y[te], p))
            aucs.append(roc_auc_score(y[te], p))
    return (float(np.mean(aps)) if aps else 0.0), (float(np.mean(aucs)) if aucs else 0.5), oof


def select(X: np.ndarray, y: np.ndarray, features: list[str], cfg: dict[str, Any]) -> dict[str, Any]:
    """Tune every candidate; best per family and overall (by CV average precision, then AUC)."""
    results = []
    for family, params, make in candidates(features, cfg.get("tuning", "full")):
        ap, auc, oof = cross_validate(make, X, y, cfg["cv_folds"])
        results.append({"family": family, "params": params, "cv_ap": ap, "cv_auc": auc, "make": make, "oof": oof})
    best_by_family: dict[str, dict[str, Any]] = {}
    for r in results:
        b = best_by_family.get(r["family"])
        if b is None or (r["cv_ap"], r["cv_auc"]) > (b["cv_ap"], b["cv_auc"]):
            best_by_family[r["family"]] = r
    best = max(best_by_family.values(), key=lambda r: (r["cv_ap"], r["cv_auc"]))
    return {"best": best, "by_family": best_by_family, "n_configs": len(results)}


# --------------------------------------------------------------------------- #
# Tiers (false-alarm control)
# --------------------------------------------------------------------------- #

def precision_cutoff(scores: np.ndarray, y: np.ndarray, target: float, min_support: int) -> tuple[float, str]:
    """Lowest score cut-off whose precision (on out-of-fold scores) is still >= target, flagging >= min_support.
    Falls back to the cut-off with the best F0.5 (precision weighted 2x over recall)."""
    ok = ~np.isnan(scores)
    s, t = scores[ok], y[ok]
    order = np.argsort(-s, kind="stable")
    s, t = s[order], t[order]
    tp = np.cumsum(t)
    k = np.arange(1, len(s) + 1)
    prec = tp / k
    rec = tp / max(t.sum(), 1)
    # only cut between distinct scores
    last_of_value = np.r_[s[1:] != s[:-1], True]
    good = np.where(last_of_value & (prec >= target) & (k >= min_support))[0]
    if len(good):
        return float(s[good.max()]), f"precision>={target}"
    f05 = (1.25 * prec * rec) / np.maximum(0.25 * prec + rec, 1e-9)
    f05[~last_of_value | (k < min_support)] = -1
    return float(s[int(np.argmax(f05))]), "best F0.5 (target not reachable)"


def tier_of(score: float, high: float, medium: float) -> str:
    return "High" if score >= high else "Medium" if score >= medium else "Low"


def tier_metrics(y: np.ndarray, tiers: list[str], days: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, members in (("High", {"High"}), ("High+Medium", {"High", "Medium"})):
        flag = np.array([t in members for t in tiers])
        tp = int((flag & (y == 1)).sum())
        fa = int((flag & (y == 0)).sum())
        out[name] = {"flagged": int(flag.sum()), "true_severe": tp, "false_alarms": fa,
                     "precision": round(tp / flag.sum(), 3) if flag.sum() else None,
                     "recall": round(tp / y.sum(), 3) if y.sum() else None,
                     "false_alarms_per_day": round(fa / days, 3) if days else None}
    return out


def score_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    both = 0 < y.sum() < len(y)
    return {"n": int(len(y)), "severe": int(y.sum()), "base_rate": round(float(y.mean()), 3) if len(y) else None,
            "auc": round(float(roc_auc_score(y, p)), 3) if both else None,
            "average_precision": round(float(average_precision_score(y, p)), 3) if both else None}


# --------------------------------------------------------------------------- #
# Explanations
# --------------------------------------------------------------------------- #

def drivers_for(row: dict[str, Any], top: list[str], dev: pl.DataFrame, direction: dict[str, int], n: int) -> list[dict[str, Any]]:
    """Features (most important first) where this incident is unusual in the risky direction (top 20% of past)."""
    out = []
    for f in top:
        v = float(row[f])
        col = dev[f].to_numpy()
        pct = float((col <= v).mean()) if direction[f] > 0 else float((col >= v).mean())
        if pct >= 0.8 and (v != 0 or direction[f] < 0):
            word = "higher" if direction[f] > 0 else "lower"
            out.append({"feature": f, "label": LABELS[f], "value": round(v, 2), "percentile": round(pct, 2),
                        "text": f"{LABELS[f]}: {round(v, 1):g} ({word} than {pct:.0%} of past incidents)"})
        if len(out) == n:
            break
    return out


def template_note(inc: dict[str, Any], rec: dict[str, Any], window_minutes: int = 5) -> dict[str, Any]:
    fe = early_root(inc, window_minutes)
    tl = first_window_timeline(inc, window_minutes) or [{}]
    es = rec["early_signals"]
    why = "; ".join(d["text"] for d in rec["drivers"]) or "score above the High cut-off"
    where = fe.get("node") or fe.get("midplane") or "a system service"
    return {
        "source": "template",
        "headline": f"{rec['risk_tier']} risk ({rec['risk_pattern']}): {fe.get('service')} errors starting on "
                    f"{fe.get('rack') or fe.get('midplane') or 'a system service'} ({fe.get('event_id')})",
        "what_is_happening": f"First error at {fe.get('time')} on {where}: {(fe.get('message') or '')[:140]}. "
                             f"First {window_minutes} min: {es['e_fatal']:g} FATAL lines across {es['e_racks']:g} racks, "
                             f"{es['e_templates']:g} error message types.",
        "why_this_rating": why,
        "check_first": [f"Inspect {where} (first error location, line {fe.get('line_id')}).",
                        f"Look for repeats of {tl[0].get('event_id')} '{(tl[0].get('template') or '')[:80]}'.",
                        f"Watch for spread beyond {fe.get('rack') or 'this location'} in the next windows."],
    }


NOTE_SYSTEM = ("You are an SRE assistant for the IBM Blue Gene/L supercomputer. Write a short operator note about one "
               "incident. Use only the facts given; do not invent numbers or causes you cannot support. Reply with one "
               "JSON object: {\"headline\": str (<= 15 words), \"what_is_happening\": str (<= 2 sentences), "
               "\"why_this_rating\": str (1 sentence), \"check_first\": [3 short imperative steps]}.")


def llm_note(inc: dict[str, Any], rec: dict[str, Any], cfg: dict[str, Any], window_minutes: int = 5) -> dict[str, Any] | None:
    """Only facts visible in the first window go to the LLM (no labels, no whole-incident totals)."""
    fe = early_root(inc, window_minutes)
    facts = {
        "incident": inc["incident_id"], "start": inc["start_time"], "risk_tier": rec["risk_tier"],
        "risk_score": rec["risk_score"], "why_rated": [d["text"] for d in rec["drivers"]],
        "risk_patterns": [f"{p['pattern']}: {p['because']}" for p in rec["risk_patterns"]],
        ("likely_root_cause" if fe.get("visible_at_rating") else "first_error"):
            {k: fe.get(k) for k in ("time", "rack", "midplane", "node", "service", "level", "event_id", "line_id")} |
            {"message": (fe.get("message") or "")[:160]},
        f"first_{window_minutes}_minutes": rec["early_signals"],
        "message_types_in_order": [{"event_id": t["event_id"], "component": t["service"], "where": t["place"],
                                    "template": (t["template"] or "")[:100]}
                                   for t in first_window_timeline(inc, window_minutes)[:5]],
    }
    reply = llm.ask_json(json.dumps(facts, default=str), NOTE_SYSTEM, purpose="prediction_notes", cfg=cfg, max_tokens=1500)
    if not isinstance(reply, dict) or "headline" not in reply:
        return None
    return {"source": "llm", **{k: reply.get(k) for k in ("headline", "what_is_happening", "why_this_rating", "check_first")}}


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #

class PredictionAgent:
    name = "prediction_agent"

    def run(self, incidents_path: str | Path, windows_path: str | Path, parsed_path: str | Path,
            splits: dict[str, Any], output_dir: str | Path, cfg: dict[str, Any], window_minutes: int = 5,
            flags_path: str | Path | None = None, incident_lines_path: str | Path | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        pcfg = cfg["prediction"]
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        incidents = load_incidents(incidents_path)
        if not incidents:
            metrics = {"question": "Given the first 5 minutes of an incident, will it turn severe?",
                       "chosen_model": {"family": "none", "reason": "no incidents"}, "tier_counts": dict.fromkeys(TIERS, 0),
                       "evaluation": {}, "notes": {"incidents_with_notes": 0, "from_llm": 0, "from_template": 0},
                       "target": {}, "tiers": {}, "elapsed_seconds": round(time.perf_counter() - t0, 1)}
            (out_dir / "risk_forecast.json").write_text("[]", encoding="utf-8")
            (out_dir / "prediction_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            (out_dir / "system_risk.json").write_text(json.dumps({"available": False, "reason": "no incidents"}), encoding="utf-8")
            return {"risk_forecast_path": str(out_dir / "risk_forecast.json"),
                    "prediction_metrics_path": str(out_dir / "prediction_metrics.json"),
                    "system_risk_path": str(out_dir / "system_risk.json"), "records": [], "metrics": metrics}
        by_id = {i["incident_id"]: i for i in incidents}
        lines_path = incident_lines_path or Path(incidents_path).with_name("incident_lines.parquet")
        table = build_table(incidents, windows_path, parsed_path, lines_path, splits, window_minutes, flags_path)
        assert not LABEL_COLS & (set(EARLY_FEATURES) | set(FULL_FEATURES)), "label column used as a feature"

        # ---- target (labels used here and in evaluation only) ----
        dev = table.filter(pl.col("split").is_in(["train", "val"]))
        train = table.filter(pl.col("split") == "train")
        thr = float(train["labelled_alerts"].quantile(pcfg["severe_quantile"])) if train.height else 1.0
        thr = max(thr, 1.0)
        table = table.with_columns((pl.col("labelled_alerts") >= thr).cast(pl.Int64).alias("severe"))
        dev = table.filter(pl.col("split").is_in(["train", "val"]))
        y_dev = dev["severe"].to_numpy()
        X = lambda df, F: _signed_log(df.select(F).to_numpy().astype(float))  # noqa: E731

        enough = dev.height >= 30 and 5 <= y_dev.sum() <= dev.height - 5
        sel = sel_full = None
        if enough:
            print(f"[prediction] tuning on {dev.height} train+val incidents ({int(y_dev.sum())} severe)", flush=True)
            # a big grid on a small history mostly overfits the CV: use the quick grid below 200 incidents
            sel = select(X(dev, EARLY_FEATURES), y_dev, EARLY_FEATURES,
                         pcfg if dev.height >= 200 else {**pcfg, "tuning": "quick"})
            sel_full = select(X(dev, FULL_FEATURES), y_dev, FULL_FEATURES, {**pcfg, "tuning": "quick"})
            best = sel["best"]
            model = best["make"]().fit(X(dev, EARLY_FEATURES), y_dev)
            high, high_how = precision_cutoff(best["oof"], y_dev, pcfg["high_precision_target"], pcfg["min_high_support"])
            med, med_how = precision_cutoff(best["oof"], y_dev, pcfg["medium_precision_target"], pcfg["min_high_support"])
            med = min(med, high)
            chosen = {"family": best["family"], "params": best["params"], "cv_ap": round(best["cv_ap"], 3),
                      "cv_auc": round(best["cv_auc"], 3)}
        else:   # too little history (e.g. the 2k sample): rule baseline, quantile tiers
            print("[prediction] too few incidents to train; using the rule baseline", flush=True)
            model = RuleModel(EARLY_FEATURES.index("e_fatal"))
            s = model.predict_proba(X(table, EARLY_FEATURES))[:, 1] if table.height else np.array([])
            high = float(np.quantile(s, 0.9)) if len(s) else 1.0
            med = float(np.quantile(s, 0.7)) if len(s) else 1.0
            high_how = med_how = "quantile fallback (too little data)"
            chosen = {"family": "rule", "params": {"feature": "e_fatal"}, "fallback": True}

        scores = model.predict_proba(X(table, EARLY_FEATURES))[:, 1] if table.height else np.array([])
        table = table.with_columns(pl.Series("risk_score", scores, dtype=pl.Float64))
        tiers = [tier_of(s, high, med) for s in scores]
        table = table.with_columns(pl.Series("risk_tier", tiers, dtype=pl.String))

        # ---- explanations ----
        top_feats, importance = EARLY_FEATURES, []
        direction = {f: 1 for f in EARLY_FEATURES}
        if enough:
            Xd = X(dev, EARLY_FEATURES)
            pi = permutation_importance(model, Xd, y_dev, scoring="average_precision", n_repeats=5, random_state=0)
            order = np.argsort(-pi.importances_mean)
            importance = [{"feature": EARLY_FEATURES[i], "label": LABELS[EARLY_FEATURES[i]],
                           "importance": round(float(pi.importances_mean[i]), 4)} for i in order]
            top_feats = [EARLY_FEATURES[i] for i in order if pi.importances_mean[i] > 0][:8]
            dev_scores = model.predict_proba(Xd)[:, 1]
            for f in EARLY_FEATURES:
                col = dev[f].to_numpy()
                r = spearmanr(col, dev_scores)[0] if np.ptp(col) > 0 and np.ptp(dev_scores) > 0 else 1.0
                direction[f] = -1 if (r == r and r < 0) else 1
        ref = table.filter(pl.col("split").is_in(["train", "val"])) if enough else table

        # evidence lines (first 5 minutes) for every incident, looked up once
        ev_ids = {r["incident_id"]: evidence_ids(by_id[r["incident_id"]], window_minutes, pcfg["evidence_lines"])
                  for r in table.select("incident_id").iter_rows(named=True)}
        wanted = sorted({i for v in ev_ids.values() for i in v})
        lookup = {r["line_id"]: r for r in pl.scan_parquet(parsed_path).filter(pl.col("line_id").is_in(wanted))
                  .select("line_id", pl.col("timestamp").cast(pl.String).alias("time"), "rack", pl.col("resource").alias("node"),
                          pl.col("service").alias("component"), "level", "event_id",
                          pl.col("message").str.slice(0, 160)).collect().iter_rows(named=True)}

        records = []
        for row in table.iter_rows(named=True):
            inc = by_id[row["incident_id"]]
            rc = inc["root_cause"]
            pats = risk_patterns(row, inc, pcfg["patterns"], window_minutes)
            records.append({
                "incident_id": row["incident_id"], "start": str(row["start"]), "end": str(row["end"]),
                "split": row["split"], "is_holdout": bool(row["is_holdout"]),
                "in_sample": row["split"] in ("train", "val"),
                "risk_score": round(float(row["risk_score"]), 4), "risk_tier": row["risk_tier"],
                "risk_pattern": pats[0]["pattern"], "risk_patterns": pats,
                "drivers": drivers_for(row, top_feats, ref, direction, pcfg["drivers"]) if row["risk_tier"] != "Low" else [],
                "evidence": [lookup[i] for i in ev_ids[row["incident_id"]] if i in lookup],
                "early_signals": {k: round(float(row[k]), 2) for k in
                                  ("e_lines", "e_fatal", "e_racks", "e_midplanes", "e_components", "e_templates", "w_score",
                                   "p_corrected", "p_timeout_retry", "p_restart", "h_incidents_24h")},
                "scope": inc["scope"],
                "root_cause_hint": {"line_id": rc["line_id"], "rack": rc["rack"], "midplane": rc["midplane"],
                                    "service": rc["service"], "event_id": rc["event_id"], "confidence": rc["confidence"],
                                    "visible_at_rating": early_root(inc, window_minutes)["visible_at_rating"]},
                "note": None,
            })

        # ---- operator notes for the top High incidents of the live (test) period ----
        live = sorted((r for r in records if r["risk_tier"] == "High" and r["split"] == "test"),
                      key=lambda r: -r["risk_score"])[: pcfg["llm_notes"]]
        n_llm = 0
        for r in live:
            note = llm_note(by_id[r["incident_id"]], r, cfg, window_minutes)
            n_llm += note is not None
            r["note"] = note or template_note(by_id[r["incident_id"]], r, window_minutes)

        # ---- evaluation ----
        evaluation: dict[str, Any] = {}
        days = lambda df: max((df["start"].max() - df["start"].min()).total_seconds() / 86400, 1e-9) if df.height else 0  # noqa: E731
        parts = {"test": table.filter(pl.col("split") == "test"), "holdout": table.filter(pl.col("is_holdout"))}
        for name, df in parts.items():
            y = df["severe"].to_numpy()
            evaluation[name] = {**score_metrics(y, df["risk_score"].to_numpy()),
                                "days": round(days(df), 1), "tiers": tier_metrics(y, df["risk_tier"].to_list(), days(df))}
        # ---- is it foresight or recognition? (the incident's own alerts in its first 5 min; evaluation only) ----
        for name, df in parts.items():
            tt = df
            already = (tt["first_window_alerts"] >= thr).to_numpy()
            y = tt["severe"].to_numpy()
            later = (tt["labelled_alerts"] - tt["first_window_alerts"] > 0).to_numpy()
            s = tt["risk_score"].to_numpy()
            nf = ~already
            evaluation[name]["foresight_check"] = {
                "severe_already_severe_in_first_window": int((already & (y == 1)).sum()),
                "severe_that_became_severe_later": int((~already & (y == 1)).sum()),
                "high_rated_already_severe": int((already & (tt["risk_tier"] == "High").to_numpy()).sum()),
                "auc_on_not_yet_severe": score_metrics(y[nf], s[nf])["auc"],
                "auc_more_alerts_after_first_window": score_metrics(later[nf].astype(int), s[nf])["auc"],
                "meaning": "Most severe incidents are already severe in their first 5 minutes; on the rest the score is "
                           "weak. This is an early severity assessment, not a forecast of future failures.",
            }
        if enough:
            oof = sel["best"]["oof"]
            ok = ~np.isnan(oof)
            evaluation["train_val_out_of_fold"] = {
                **score_metrics(y_dev[ok], oof[ok]),
                "tiers": tier_metrics(y_dev[ok], [tier_of(s, high, med) for s in oof[ok]], days(dev.filter(pl.Series(ok))))}
            comparison = []
            for label, s_, F in (("early", sel, EARLY_FEATURES), ("full_incident_reference", sel_full, FULL_FEATURES)):
                for fam, r in s_["by_family"].items():
                    m = r["make"]().fit(X(dev, F), y_dev)
                    row = {"features": label, "family": fam, "params": r["params"], "cv_ap": round(r["cv_ap"], 3),
                           "cv_auc": round(r["cv_auc"], 3), "chosen": label == "early" and r is sel["best"]}
                    for name, df in parts.items():
                        sm = score_metrics(df["severe"].to_numpy(), m.predict_proba(X(df, F))[:, 1])
                        row[f"{name}_auc"], row[f"{name}_ap"] = sm["auc"], sm["average_precision"]
                    comparison.append(row)
            evaluation["model_comparison"] = comparison

        metrics = {
            "question": "Given the first 5 minutes of an incident, will it turn severe?",
            "target": {"definition": f"severe = labelled_alerts >= {thr:g} (the {pcfg['severe_quantile']:.0%} quantile of train incidents)",
                       "threshold": thr,
                       "base_rate": {s: round(float(g["severe"].mean()), 3) for s, g in
                                     ((s, table.filter(pl.col("split") == s)) for s in ("train", "val", "test")) if g.height}},
            "protocol": "Features from the first window + history only. Tuning: time-ordered CV on train+val, "
                        "selection by average precision. Tier cut-offs from out-of-fold train+val scores. "
                        "Test and holdout scored once.",
            "features": {"early": EARLY_FEATURES, "full_reference": FULL_FEATURES},
            "n_configs_tried": (sel["n_configs"] + sel_full["n_configs"]) if enough else 0,
            "chosen_model": chosen,
            "tiers": {"high_cutoff": round(high, 4), "high_rule": high_how, "medium_cutoff": round(med, 4), "medium_rule": med_how,
                      "high_precision_target": pcfg["high_precision_target"],
                      "medium_precision_target": pcfg["medium_precision_target"]},
            "tier_counts": {t: tiers.count(t) for t in TIERS},
            "evaluation": evaluation,
            "feature_importance": importance,
            "notes": {"incidents_with_notes": len(live), "from_llm": n_llm, "from_template": len(live) - n_llm},
        }
        # ---- risk patterns per tier, and the system risk gauge ----
        metrics["risk_patterns"] = {
            t: {p: sum(1 for r in records if r["risk_tier"] == t and r["risk_pattern"] == p)
                for p in sorted({r["risk_pattern"] for r in records})} for t in TIERS}
        gauge = system_risk(records, splits, window_minutes, pcfg["system_risk_horizon_minutes"])
        metrics["system_risk"] = {k: v for k, v in gauge.items() if k != "series"}
        metrics["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
        (out_dir / "risk_forecast.json").write_text(json.dumps(records, indent=1, default=str), encoding="utf-8")
        (out_dir / "prediction_metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
        (out_dir / "system_risk.json").write_text(json.dumps(gauge, indent=1, default=str), encoding="utf-8")
        return {"risk_forecast_path": str(out_dir / "risk_forecast.json"),
                "prediction_metrics_path": str(out_dir / "prediction_metrics.json"),
                "system_risk_path": str(out_dir / "system_risk.json"),
                "records": records, "metrics": metrics}
