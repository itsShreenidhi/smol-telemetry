"""Task-specific ML. Models are trained only by calculate_now(); one model file per task.
Metrics and version metadata live in SQLite (ml_runs, ml_metrics)."""
from __future__ import annotations

import importlib.util
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

import analysis
import data

NOT_FEATURES = {"lap", "start_s", "samples", "label_anomaly"}  # ids, times, counts, labels
NOT_FEATURE_PREFIXES = ("anomaly_label", "sample_id")           # label / id channel statistics
LOWER_IS_BETTER = {"mae", "rmse"}


# ---------- dataset and split ----------
@dataclass
class Dataset:
    df: pd.DataFrame          # one row per lap, session order
    feats: list[str]
    tr: np.ndarray
    te: np.ndarray
    kind: str                 # regression | detection
    domain: str

    @property
    def X(self) -> pd.DataFrame:
        return self.df[self.feats].astype(float)

    @property
    def y(self) -> pd.Series | None:
        return self.df["lap_time_s"] if self.kind == "regression" else None

    @property
    def labels(self) -> pd.Series:
        return self.df["label_anomaly"] if "label_anomaly" in self.df else pd.Series(
            np.nan, index=self.df.index)


def split(n: int, c: dict) -> tuple[np.ndarray, np.ndarray]:
    """Time-ordered: last test_fraction for test, purge_laps rows dropped before it."""
    m = c["ml"]
    if n < m["min_rows"]:
        raise ValueError(f"need {m['min_rows']}+ laps for training, have {n}")
    n_test = int(round(n * m["test_fraction"]))
    if n_test < m["min_test"]:
        raise ValueError(f"test split would have {n_test} laps; need {m['min_test']}+")
    n_train = n - n_test - m["purge_laps"]
    if n_train < 2:
        raise ValueError("too few training laps after the test split and purge gap")
    return np.arange(n_train), np.arange(n - n_test, n)


def _load(task: str, sids: list[str], c: dict) -> Dataset:
    spec = c["ml"]["tasks"].get(task)
    if spec is None:
        raise ValueError(f"unknown task '{task}'")
    if not sids:
        raise ValueError("no sessions selected")
    domains = {data.session(s)["domain"] for s in sids}
    if len(domains) > 1:
        raise ValueError("never mix data domains (fastf1, fsae, synthetic) in one training set")
    parts, skipped = [], []
    for sid in sids:
        lt, note = analysis.lap_table(data.prepare(sid))
        if lt is None:
            skipped.append(f"{sid}: {note}")
        else:
            parts.append(lt.assign(sid=sid))
    if not parts:
        raise ValueError("no laps in the selected sessions (" + "; ".join(skipped) + ")")
    df = pd.concat(parts, ignore_index=True)
    drop = NOT_FEATURES | {"sid"} | ({"lap_time_s"} if spec["kind"] == "regression" else set())
    feats = [col for col in df.columns
             if col not in drop and not col.startswith(NOT_FEATURE_PREFIXES)
             and pd.api.types.is_numeric_dtype(df[col]) and df[col].notna().all()]
    if not feats:
        raise ValueError("no feature column is free of gaps in every lap")
    tr, te = split(len(df), c)
    return Dataset(df, feats, tr, te, spec["kind"], domains.pop())


# ---------- models ----------
def _make(name: str, n_train: int, seed: int):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge())
    if name == "random_forest":
        return RandomForestRegressor(random_state=seed)
    if name == "gradient_boosting":
        return GradientBoostingRegressor(random_state=seed)
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(random_state=seed)
    if name == "isolation_forest":
        return IsolationForest(random_state=seed)
    if name == "lof":
        k = max(2, min(20, n_train - 1))
        return make_pipeline(StandardScaler(), LocalOutlierFactor(n_neighbors=k, novelty=True))
    if name == "one_class_svm":
        return make_pipeline(StandardScaler(), OneClassSVM())
    raise ValueError(f"unknown model '{name}'")


def available(task: str, c: dict | None = None) -> list[str]:
    """Candidate names for a task; xgboost only if installed and not switched off."""
    c = c or data.cfg()
    xgb_ok = (c["environment"]["features"].get("xgboost") != "off"
              and importlib.util.find_spec("xgboost") is not None)
    return [n for n in c["ml"]["tasks"][task]["candidates"] if n != "xgboost" or xgb_ok]


def _fit(name: str, d: Dataset, c: dict):
    est = _make(name, len(d.tr), c["ml"]["seed"])
    X = d.X.iloc[d.tr]
    est.fit(X, d.y.iloc[d.tr]) if d.kind == "regression" else est.fit(X)
    return est


def _score(est, d: Dataset, feats: list[str] | None = None) -> dict[str, float]:
    X = d.X.iloc[d.te][feats or d.feats]
    t0 = time.perf_counter()
    pred = est.predict(X)
    m = {"latency_ms": (time.perf_counter() - t0) / len(X) * 1000}
    if d.kind == "regression":
        y = d.y.iloc[d.te]
        return {"mae": float(mean_absolute_error(y, pred)),
                "rmse": float(np.sqrt(mean_squared_error(y, pred))),
                "r2": float(r2_score(y, pred)), **m}
    flag = np.asarray(pred) == -1
    m["flag_rate"] = float(flag.mean())
    lab = d.labels.iloc[d.te]
    ok = lab.notna().to_numpy()
    if ok.any() and set(lab[ok].astype(int)) == {0, 1}:  # both classes, else no quality metric
        y = lab[ok].astype(int)
        m |= {"precision": float(precision_score(y, flag[ok], zero_division=0)),
              "recall": float(recall_score(y, flag[ok], zero_division=0)),
              "f1": float(f1_score(y, flag[ok], zero_division=0))}
    return m


def _run_models(names: list[str], d: Dataset, c: dict) -> list[dict]:
    out = []
    for n in names:
        est = _fit(n, d, c)
        out.append({"model": n, "estimator": est, "metrics": _score(est, d)})
    return out


def _lower(prim: str) -> bool:
    return prim in LOWER_IS_BETTER


def _best(results: list[dict], prim: str) -> dict | None:
    ok = [r for r in results if np.isfinite(r["metrics"].get(prim, np.nan))]
    if not ok:
        return None
    return (min if _lower(prim) else max)(ok, key=lambda r: r["metrics"][prim])


def _gain(ref: float, best: float, lower: bool) -> float:
    delta = (ref - best) if lower else (best - ref)
    if ref == 0:
        return 0.0 if delta == 0 else (1.0 if delta > 0 else -1.0)
    return float(delta / abs(ref))


def compare_models(task: str, sids: list[str], names: list[str] | None = None):
    """All candidates on the same split, sorted by the primary metric. Nothing is stored."""
    c = data.cfg()
    d = _load(task, sids, c)
    rows = [{"model": r["model"], **r["metrics"]}
            for r in _run_models(names or available(task, c), d, c)]
    out, prim = pd.DataFrame(rows), c["ml"]["tasks"][task]["primary"]
    if prim in out and out[prim].notna().any():
        out = out.sort_values(prim, ascending=_lower(prim), kind="stable", ignore_index=True)
    return out, {"n_train": len(d.tr), "n_test": len(d.te), "features": d.feats, "datasets": sids}


# ---------- active model file (one per task) ----------
def model_path(task: str):
    return data.data_dir() / "model" / f"{task}.joblib"


def active(task: str) -> dict | None:
    p = model_path(task)
    return joblib.load(p) if p.exists() else None


def _save(task: str, payload: dict) -> None:
    p = model_path(task)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    joblib.dump(payload, tmp)
    os.replace(tmp, p)  # replaces the single file; nothing old is kept


# ---------- Calculate Now ----------
def _runs(task: str) -> list[dict]:
    with data.db() as con:
        rows = con.execute("SELECT * FROM ml_runs WHERE task=? ORDER BY id", (task,)).fetchall()
    return [dict(r) for r in rows]


def calculate_now(task: str, sids: list[str], selected: str = "auto") -> dict:
    """Retrain + evaluate + maybe promote. Call only from an explicit user action."""
    c = data.cfg()
    if not c["env"]["allow_training"]:
        raise RuntimeError("training is disabled on this device; train on the Windows machine")
    spec, mcfg = c["ml"]["tasks"][task], c["ml"]
    prim = spec["primary"]
    names = available(task, c)
    if selected != "auto":
        if selected not in names:
            raise ValueError(f"model '{selected}' is not available for {task}: {names}")
        names = [selected]
    d = _load(task, sids, c)
    used = [s for s in sids if (d.df["sid"] == s).any()]
    # (1) new data vs previous runs, start point
    seen = {s for r in _runs(task) for s in json.loads(r["datasets"])}
    new = [s for s in used if s not in seen]
    start = ""
    for s in new:
        rows = d.df[d.df["sid"] == s]
        start = f"{s} lap {int(rows['lap'].iloc[0])}"
        break
    first, last = d.df.iloc[0], d.df.iloc[-1]
    period = f"{first['sid']} lap {int(first['lap'])} .. {last['sid']} lap {int(last['lap'])}"
    # (3) reference: active model if usable, else the baseline fitted on this split
    act = active(task)
    if act and set(act["features"]) <= set(d.feats):
        ref = {"model": f"active v{act['version']} ({act['model']})", "source": "active",
               "metrics": _score(act["estimator"], d, act["features"])}
    else:
        ref = {"model": spec["baseline"], "source": "baseline",
               "metrics": _score(_fit(spec["baseline"], d, c), d)}
    # (4) candidates, same split
    results = _run_models(names, d, c)
    best = _best(results, prim)
    # (5) verdict
    ref_v = ref["metrics"].get(prim, np.nan)
    if best is None or not np.isfinite(ref_v):
        verdict, gain = "not comparable", None
    else:
        gain = _gain(ref_v, best["metrics"][prim], _lower(prim))
        verdict = ("improvement" if gain >= mcfg["min_improve"]
                   else "regression" if gain <= -mcfg["min_improve"] else "no meaningful change")
    # (6) validation
    problems = []
    if best is None:
        problems.append("no labelled anomaly laps of both classes in the test split"
                        if d.kind == "detection" else f"no candidate has a finite {prim}")
    else:
        bm = best["metrics"]
        if bm["latency_ms"] > mcfg["max_latency_ms"]:
            problems.append(f"latency {bm['latency_ms']:.1f} ms above {mcfg['max_latency_ms']}")
        if d.kind == "regression" and not bm["r2"] > 0:
            problems.append(f"R2 {bm['r2']:.3f} is not above 0")
    promoted = not problems and (verdict == "improvement" or act is None)
    reason = ("; ".join(problems) if problems
              else "validated; improvement over reference" if promoted and verdict == "improvement"
              else "validated; no active model yet" if promoted
              else f"{verdict}; active model kept")
    # (7) write model + store run
    version = (act["version"] if act else 0) + 1 if promoted else (act["version"] if act else None)
    if promoted:
        _save(task, {"task": task, "model": best["model"], "version": version,
                     "features": d.feats, "estimator": best["estimator"], "domain": d.domain,
                     "metrics": best["metrics"], "datasets": used, "data_period": period,
                     "trained": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    best_json = {"model": best["model"], "metrics": best["metrics"]} if best else None
    with data.db() as con:
        run_id = con.execute(
            "INSERT INTO ml_runs (ts, task, selected, version, promoted, verdict, reason, datasets,"
            " new_datasets, start_point, data_period, features, n_train, n_test, reference, best,"
            " improvement) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (ts, task, selected, version, int(promoted), verdict, reason, json.dumps(used),
             json.dumps(new), start, period, json.dumps(d.feats), len(d.tr), len(d.te),
             json.dumps({k: ref[k] for k in ("model", "source", "metrics")}),
             json.dumps(best_json), gain)).lastrowid
        rows = [(run_id, ref["model"], "reference", k, v) for k, v in ref["metrics"].items()]
        rows += [(run_id, r["model"], "candidate", k, v) for r in results
                 for k, v in r["metrics"].items()]
        con.executemany("INSERT INTO ml_metrics VALUES (?,?,?,?,?)",
                        [r for r in rows if np.isfinite(r[4])])
    table = [{"model": ref["model"], "role": "reference", **ref["metrics"]}] + [
        {"model": r["model"], "role": "candidate", **r["metrics"]} for r in results]
    return {"run_id": run_id, "task": task, "selected": selected, "verdict": verdict,
            "improvement": gain, "promoted": promoted, "version": version, "reason": reason,
            "datasets": used, "new_datasets": new, "start_point": start, "data_period": period,
            "n_train": len(d.tr), "n_test": len(d.te), "features": d.feats, "table": table}


# ---------- history ----------
def history(task: str | None = None) -> pd.DataFrame:
    c = data.cfg()
    with data.db() as con:
        rows = con.execute("SELECT * FROM ml_runs" + (" WHERE task=?" if task else "")
                           + " ORDER BY id", (task,) if task else ()).fetchall()
    out = []
    for r in rows:
        prim = c["ml"]["tasks"][r["task"]]["primary"]
        ref, best = json.loads(r["reference"]), json.loads(r["best"]) or {}
        out.append({
            "run": r["id"], "ts": r["ts"], "task": r["task"], "selected": r["selected"],
            "version": r["version"], "promoted": bool(r["promoted"]), "verdict": r["verdict"],
            "improvement": r["improvement"], "metric": prim, "reference_model": ref["model"],
            "reference_value": ref["metrics"].get(prim), "best_model": best.get("model"),
            "best_value": best.get("metrics", {}).get(prim), "reason": r["reason"],
            "datasets": ", ".join(json.loads(r["datasets"])), "start_point": r["start_point"],
            "data_period": r["data_period"], "n_train": r["n_train"], "n_test": r["n_test"]})
    return pd.DataFrame(out)


def run_metrics(run_id: int) -> pd.DataFrame:
    with data.db() as con:
        rows = con.execute("SELECT * FROM ml_metrics WHERE run_id=? ORDER BY rowid", (run_id,))
        return pd.DataFrame([dict(r) for r in rows.fetchall()])


# ---------- inference (no UI code) ----------
def _usable(p, task: str):
    """(active payload, lap table) or (None, reason)."""
    act = active(task)
    if act is None:
        return None, f"no active {task} model; press Calculate Now"
    if act["domain"] != p.session["domain"]:
        return None, f"model was trained on {act['domain']} data"
    lt, note = analysis.lap_table(p)
    if lt is None:
        return None, note
    miss = [f for f in act["features"] if f not in lt or lt[f].isna().any()]
    if miss:
        return None, f"session lacks model feature(s): {', '.join(miss)}"
    return (act, lt), ""


def predict_lap_times(p):
    got, note = _usable(p, "lap_time")
    if got is None:
        return None, note
    act, lt = got
    pred = act["estimator"].predict(lt[act["features"]].astype(float))
    return (pd.DataFrame({"lap": lt["lap"], "predicted_s": pred, "actual_s": lt["lap_time_s"],
                          "error_s": pred - lt["lap_time_s"]}),
            f"predicted by v{act['version']} {act['model']}; actual from timing")


def anomaly_flags(p):
    """Flags only when the active model's validated F1 meets min_f1_alert."""
    act = active("anomaly")
    min_f1 = data.cfg()["ml"]["min_f1_alert"]
    if act is not None:
        f1 = act["metrics"].get("f1")
        if f1 is None or f1 < min_f1:
            shown = "n/a" if f1 is None else f"{f1:.2f}"
            return None, f"alerts suppressed: validated F1 {shown} is below {min_f1}"
    got, note = _usable(p, "anomaly")
    if got is None:
        return None, note
    act, lt = got
    flag = act["estimator"].predict(lt[act["features"]].astype(float)) == -1
    return (pd.DataFrame({"lap": lt["lap"], "anomaly": flag}),
            f"predicted by v{act['version']} {act['model']} (validated F1 {act['metrics']['f1']:.2f})")


def all_insights(p) -> list[dict]:
    """Measured/derived insights plus predicted anomaly flags (when validated)."""
    out = analysis.insights(p)
    flags, _ = anomaly_flags(p)
    if flags is not None:
        out += [{"severity": "yellow", "kind": "predicted", "source": "anomaly model",
                 "message": f"lap {int(lap)} flagged anomalous by the active model"}
                for lap in flags.loc[flags["anomaly"], "lap"]]
    return out
