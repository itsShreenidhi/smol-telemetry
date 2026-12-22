"""Analytics on prepared sessions. Functions return (DataFrame | None, note).
None = cannot compute; note names the missing/invalid input. No imputation."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import data

G = 9.80665
G_UNITS = {"g": 1.0, "m/s2": 1 / G, "m/s^2": 1 / G}
YAW_UNITS = {"deg/s": np.pi / 180, "rad/s": 1.0}
TEMPS = ("coolant_temp", "oil_temp", "tyre_temp")
MIN_SAMPLES = 10


# ---------- helpers ----------
def _num(p, ch: str) -> bool:
    return ch in p.df and pd.api.types.is_numeric_dtype(p.df[ch])


def _need(p, *chs: str) -> str:
    miss = [c for c in chs if not _num(p, c)]
    return f"missing channel(s): {', '.join(miss)}" if miss else ""


def _unit(p, ch: str) -> str:
    return p.prov.get(ch, {}).get("unit", "").lower()


def _g(p, ch: str) -> np.ndarray | None:
    """Channel in g, or None if absent / unit unknown."""
    k = G_UNITS.get(_unit(p, ch))
    return p.df[ch].to_numpy(float) * k if _num(p, ch) and k else None


def _accel(speed_ms, t) -> np.ndarray | None:
    t = np.asarray(t, float)
    if len(t) < 2 or not (np.diff(t) > 0).all():
        return None
    return data.gradient(speed_ms, t)


def _nanmax(x) -> float:
    x = np.asarray(x, float)
    return float(np.nanmax(x)) if np.isfinite(x).any() else np.nan


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    e = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)))


def _events(p, mask: np.ndarray) -> list[tuple[int, int]]:
    t = p.df["time"].to_numpy(float)
    min_s = data.cfg()["analysis"]["min_event_s"]
    return [(a, b) for a, b in _runs(mask) if t[b - 1] - t[a] >= min_s]


def _lap_at(p, i: int) -> int:
    if "lap" not in p.df or pd.isna(p.df["lap"].iloc[i]):
        return 0
    return int(p.df["lap"].iloc[i])


def _has_laps(p) -> bool:
    return "lap" in p.df and bool((p.df["lap"] > 0).any())


def _groups(p) -> list[tuple[int, pd.DataFrame]]:
    if _has_laps(p):
        return [(int(k), g) for k, g in p.df[p.df["lap"] > 0].groupby("lap")
                if len(g) >= MIN_SAMPLES]
    return [(0, p.df)]


# ---------- laps and sectors ----------
def lap_table(p):
    if m := _need(p, "time"):
        return None, m
    if not _has_laps(p):
        return None, "no laps: " + (p.lap_note or "lap numbers unavailable")
    df = p.df
    laps = df[df["lap"] > 0]
    starts = laps.groupby("lap")["time"].min().sort_values()
    pos = np.diff(df["time"].dropna().to_numpy(float))
    pos = pos[pos > 0]
    end_last = laps["time"].max() + (float(np.median(pos)) if len(pos) else 0.0)
    stat_cols = [c for c in df.columns if c not in ("time", "lap") and _num(p, c)]
    bmax = _nanmax(df["brake"]) if _num(p, "brake") else 0.0
    thr = data.cfg()["analysis"]["brake_threshold_fraction"] * bmax
    rows = []
    for i, (lap, start) in enumerate(starts.items()):
        g = laps[laps["lap"] == lap]
        if len(g) < MIN_SAMPLES:
            continue
        end = starts.iloc[i + 1] if i + 1 < len(starts) else end_last
        row = {"lap": int(lap), "start_s": float(start), "lap_time_s": float(end - start),
               "samples": len(g)}
        for c in stat_cols:
            row |= {f"{c}_mean": g[c].mean(), f"{c}_max": g[c].max(), f"{c}_min": g[c].min()}
        if _num(p, "brake"):
            row["brake_fraction"] = float((g["brake"] > thr).mean()) if bmax > 0 else 0.0
        if "anomaly_label" in df:
            row["label_anomaly"] = int(pd.to_numeric(g["anomaly_label"],
                                                     errors="coerce").max() > 0)
        rows.append(row)
    if not rows:
        return None, f"no lap has {MIN_SAMPLES}+ samples"
    return pd.DataFrame(rows), f"lap times derived from lap boundaries ({p.lap_method})"


def sector_times(p, n: int = 3):
    lt, note = lap_table(p)
    if lt is None:
        return None, note
    if m := _need(p, "distance"):
        return None, m + " (measured or derived)"
    rows = []
    for r in lt.itertuples():
        g = p.df[p.df["lap"] == r.lap]
        d, t = g["distance"].to_numpy(float), g["time"].to_numpy(float)
        if np.isnan(d).any() or (np.diff(d) < 0).any() or d[-1] <= d[0]:
            continue
        edges = d[0] + (d[-1] - d[0]) * np.arange(1, n) / n
        times = np.r_[r.start_s, np.interp(edges, d, t), r.start_s + r.lap_time_s]
        rows.append({"lap": r.lap, **{f"s{i + 1}": x for i, x in enumerate(np.diff(times))},
                     "lap_time_s": r.lap_time_s})
    if not rows:
        return None, "distance is not increasing within any lap"
    return pd.DataFrame(rows), f"derived: equal-distance sectors ({n}), not official timing"


def ideal_lap(sec: pd.DataFrame | None):
    if sec is None or sec.empty:
        return None, "needs sector times"
    cols = [c for c in sec if c[0] == "s" and c[1:].isdigit()]
    ideal, best = float(sec[cols].min().sum()), float(sec["lap_time_s"].min())
    return ({"ideal_s": ideal, "best_actual_s": best, "gap_s": best - ideal},
            "derived from best equal-distance sectors (not official)")


# ---------- speed, braking, cornering ----------
def speed_summary(p):
    if m := _need(p, "time", "speed"):
        return None, m
    k = data.SPEED_TO_MS.get(_unit(p, "speed"))
    rows = []
    for lap, g in _groups(p):
        row = {"lap": lap, "mean_speed": g["speed"].mean(), "max_speed": g["speed"].max()}
        a = _accel(g["speed"] * k, g["time"]) if k else None
        row["max_accel_ms2"] = _nanmax(a) if a is not None else np.nan
        row["max_decel_ms2"] = -float(np.nanmin(a)) if a is not None and np.isfinite(a).any() else np.nan
        rows.append(row)
    note = f"speed in {_unit(p, 'speed')}; accel/decel derived from speed"
    return pd.DataFrame(rows), note if k else note + " (skipped: unit unknown)"


def braking_events(p):
    if m := _need(p, "time", "brake", "speed"):
        return None, m
    df, a_cfg = p.df, data.cfg()["analysis"]
    b, t = df["brake"].to_numpy(float), df["time"].to_numpy(float)
    bmax = _nanmax(b)
    if not bmax > 0:
        return None, "brake channel is never active"
    ax = _g(p, "accel_x")
    if ax is not None:
        dec, src = -ax, "measured accel_x (positive = forward)"
    else:
        k = data.SPEED_TO_MS.get(_unit(p, "speed"))
        acc = _accel(df["speed"].to_numpy(float) * k, t) if k else None
        if acc is None:
            return None, "peak decel needs accel_x, or speed (known unit) with increasing time"
        dec, src = -acc / G, "derived from speed"
    mask = np.nan_to_num(b) > a_cfg["brake_threshold_fraction"] * bmax
    s = df["speed"].to_numpy(float)
    rows = [{"lap": _lap_at(p, a), "start_s": t[a], "duration_s": t[e - 1] - t[a],
             "speed_start": s[a], "speed_end": s[e - 1], "speed_drop": s[a] - s[e - 1],
             "peak_decel_g": _nanmax(dec[a:e]), "decel_source": src}
            for a, e in _events(p, mask)]
    cols = ["lap", "start_s", "duration_s", "speed_start", "speed_end", "speed_drop",
            "peak_decel_g", "decel_source"]
    return pd.DataFrame(rows, columns=cols), f"{len(rows)} braking event(s); speeds in {_unit(p, 'speed')}"


def cornering_events(p):
    if m := _need(p, "time"):
        return None, m
    ay, src = _g(p, "accel_y"), "measured accel_y"
    if ay is None:
        k, y = data.SPEED_TO_MS.get(_unit(p, "speed")), YAW_UNITS.get(_unit(p, "yaw_rate"))
        if not (k and y and _num(p, "speed") and _num(p, "yaw_rate")):
            return None, "needs accel_y, or speed and yaw_rate with known units"
        ay = p.df["speed"].to_numpy(float) * k * p.df["yaw_rate"].to_numpy(float) * y / G
        src = "derived from speed x yaw_rate"
    t = p.df["time"].to_numpy(float)
    s = p.df["speed"].to_numpy(float) if _num(p, "speed") else None
    rows = []
    for a, e in _events(p, np.abs(ay) > data.cfg()["analysis"]["corner_lat_g"]):
        row = {"lap": _lap_at(p, a), "start_s": t[a], "duration_s": t[e - 1] - t[a],
               "peak_lat_g": _nanmax(np.abs(ay[a:e]))}
        if s is not None:
            row |= {"entry_speed": s[a], "min_speed": float(np.nanmin(s[a:e])), "exit_speed": s[e - 1]}
        rows.append(row)
    cols = ["lap", "start_s", "duration_s", "peak_lat_g"] + (
        ["entry_speed", "min_speed", "exit_speed"] if s is not None else [])
    return pd.DataFrame(rows, columns=cols), f"{len(rows)} corner event(s); lateral g {src}"


# ---------- thermal, vibration, correlation ----------
def thermal(p):
    chs = [c for c in TEMPS if _num(p, c)]
    if not chs:
        return None, "needs coolant_temp, oil_temp or tyre_temp"
    if m := _need(p, "time"):
        return None, m
    rows = []
    for ch in chs:
        d = p.df[["time", ch]].dropna()
        if len(d) < 2 or d["time"].nunique() < 2:
            continue
        rows.append({"channel": ch, "start": d[ch].iloc[0], "end": d[ch].iloc[-1],
                     "max": d[ch].max(), "slope_per_min": np.polyfit(d["time"], d[ch], 1)[0] * 60})
    if not rows:
        return None, "temperature channels have too few valid samples"
    return pd.DataFrame(rows), "start/end/max measured; slope derived (linear fit per minute)"


def _vib(g: pd.DataFrame) -> dict:
    d = g[["time", "vibration"]].dropna()
    x = d["vibration"].to_numpy(float)
    x = x - x.mean() if len(x) else x
    dt = np.diff(d["time"].to_numpy(float))
    dom = np.nan
    if len(x) >= 8 and (dt > 0).all() and dt.std() / np.median(dt) <= 0.1:
        spec = np.abs(np.fft.rfft(x))
        spec[0] = 0
        dom = float(np.fft.rfftfreq(len(x), float(np.median(dt)))[np.argmax(spec)])
    return {"rms": float(np.sqrt(np.mean(x ** 2))) if len(x) else np.nan,
            "peak": float(np.abs(x).max()) if len(x) else np.nan, "dominant_hz": dom}


def vibration(p):
    if m := _need(p, "time", "vibration"):
        return None, m
    rows = [{"scope": "session", **_vib(p.df)}]
    if _has_laps(p):
        rows += [{"scope": f"lap {lap}", **_vib(g)} for lap, g in _groups(p)]
    return (pd.DataFrame(rows),
            "RMS/peak derived after mean removal; dominant frequency only for regular sampling")


def correlation(p):
    cols = [c for c in p.df if c not in ("time", "lap", "sample_id") and _num(p, c)]
    if len(cols) < 2 or len(p.df) < 3:
        return None, "needs 2+ numeric channels and 3+ rows"
    return p.df[cols].corr(), "Pearson, pairwise complete rows; constant channels give NaN"


def reference_delta(pa, lap_a: int, pb, lap_b: int, points: int = 200):
    if pa.session["domain"] != pb.session["domain"]:
        return None, "laps from different domains cannot be compared"
    curves = []
    for p, lap in ((pa, lap_a), (pb, lap_b)):
        if m := _need(p, "time", "distance"):
            return None, m
        g = p.df[p.df["lap"] == lap] if "lap" in p.df else p.df.iloc[:0]
        d, t = g["distance"].to_numpy(float), g["time"].to_numpy(float)
        if len(g) < MIN_SAMPLES or np.isnan(d).any() or (np.diff(d) < 0).any() or d[-1] <= d[0]:
            return None, f"lap {lap} of {p.sid}: too few samples or distance not increasing"
        curves.append((d - d[0], t - t[0]))
    grid = np.linspace(0, min(c[0][-1] for c in curves), points)
    ta, tb = (np.interp(grid, d, t) for d, t in curves)
    return (pd.DataFrame({"distance_m": grid, "time_a_s": ta, "time_b_s": tb, "delta_s": tb - ta}),
            "derived: delta = B - A (positive = B slower) over distance common to both laps")


# ---------- insights ----------
def insights(p) -> list[dict]:
    """Severity red|yellow|green; kind measured|derived|predicted. ML flags arrive with ml.py."""
    c = data.cfg()
    a, out = c["analysis"], []

    def add(sev: str, kind: str, src: str, msg: str) -> None:
        out.append({"severity": sev, "kind": kind, "source": src, "message": msg})

    for i in p.issues:
        add(i["level"], "measured", "data quality", f"{i['channel'] or 'data'}: {i['issue']}")
    for ch, lim in c["limits"].items():
        if _num(p, ch):
            peak = float(p.df[ch].max())
            if peak >= lim["crit"]:
                add("red", "measured", ch, f"{ch} peaked at {peak:.1f} (critical {lim['crit']})")
            elif peak >= lim["warn"]:
                add("yellow", "measured", ch, f"{ch} peaked at {peak:.1f} (warning {lim['warn']})")
    v, _ = vibration(p)
    if v is not None:
        rms = v[v["scope"] != "session"]["rms"]
        if len(rms) >= 2 and rms.iloc[0] > 0 and rms.iloc[-1] / rms.iloc[0] >= a["vibration_rise_factor"]:
            add("yellow", "derived", "vibration",
                f"vibration RMS rose x{rms.iloc[-1] / rms.iloc[0]:.2f} from first to last lap")
    lt, _ = lap_table(p)
    if lt is not None:
        times = lt["lap_time_s"]
        if len(times) >= 3 and times.mean() > 0:
            cv = float(times.std(ddof=1) / times.mean())
            if cv > a["pace_cv_warn"]:
                add("yellow", "derived", "pace", f"inconsistent pace: lap-time CV {cv:.1%}")
            elif cv < a["pace_cv_good"]:
                add("green", "derived", "pace", f"consistent pace: lap-time CV {cv:.1%}")
        if len(times) >= 2 and times.iloc[-1] == times.min():
            add("green", "derived", "pace", "latest lap is the session best")
    return out


def counts(ins: list[dict]) -> dict[str, int]:
    return {s: sum(i["severity"] == s for i in ins) for s in ("red", "yellow", "green")}


def overall(ins: list[dict]) -> str:
    n = counts(ins)
    return "red" if n["red"] else "yellow" if n["yellow"] else "green" if n["green"] else "none"


# ---------- comparison ----------
NORM_METRICS = ["mean_to_top_speed", "full_throttle_fraction", "braking_fraction",
                "lap_time_cv", "peak_decel_g"]
GROUP_FIELDS = {"vehicle": "Vehicle", "driver": "Driver", "stype": "Session type",
                "name": "Session", "run": "Run", "revision": "Revision"}
F1_VS_FSAE_NOTE = (
    "Derived, dimensionless metrics (plus peak braking g) only; fractions are time-weighted. "
    "FastF1 and FSAE differ in vehicle class, track, tyres, sensors and sampling, so these "
    "values describe driving-pattern shape, not relative performance or equivalence.")
GROUP_NOTE = ("Derived, pooled over the selected sessions. Lap times are comparable only for "
              "the same track/layout and conditions; this is not checked.")


def _lap_rows(p) -> pd.DataFrame:
    return p.df[p.df["lap"] > 0] if _has_laps(p) else p.df


def _weights(df: pd.DataFrame) -> np.ndarray | None:
    """Time each sample covers (forward dt; last = median dt). None if time unusable."""
    t = df["time"].to_numpy(float)
    dt = np.diff(t)
    if len(t) < 2 or np.isnan(t).any() or not (dt > 0).any():
        return None
    return np.r_[np.clip(dt, 0, None), np.median(dt[dt > 0])]


def _wfrac(w: np.ndarray, mask: np.ndarray, valid: np.ndarray) -> float:
    tot = w[valid].sum()
    return float(w[mask & valid].sum() / tot) if tot > 0 else np.nan


def normalized_metrics(p) -> dict[str, float]:
    """NaN where a metric's inputs are missing or invalid."""
    m = dict.fromkeys(NORM_METRICS, np.nan)
    a = data.cfg()["analysis"]
    df = _lap_rows(p)
    w = _weights(df) if _num(p, "time") else None
    if w is not None:
        if _num(p, "speed"):
            s = df["speed"].to_numpy(float)
            ok = ~np.isnan(s)
            if ok.any() and s[ok].max() > 0 and w[ok].sum() > 0:
                m["mean_to_top_speed"] = float(np.average(s[ok], weights=w[ok]) / s[ok].max())
        if _num(p, "throttle") and _unit(p, "throttle") == "%":
            x = df["throttle"].to_numpy(float)
            m["full_throttle_fraction"] = _wfrac(w, x >= a["full_throttle_pct"], ~np.isnan(x))
        if _num(p, "brake"):
            b, bmax = df["brake"].to_numpy(float), _nanmax(p.df["brake"])
            m["braking_fraction"] = (_wfrac(w, b > a["brake_threshold_fraction"] * bmax, ~np.isnan(b))
                                     if bmax > 0 else 0.0)
    lt, _ = lap_table(p)
    if lt is not None and len(lt) >= 3 and lt["lap_time_s"].mean() > 0:
        m["lap_time_cv"] = float(lt["lap_time_s"].std(ddof=1) / lt["lap_time_s"].mean())
    ev, _ = braking_events(p)
    if ev is not None and len(ev):
        m["peak_decel_g"] = float(ev["peak_decel_g"].max())
    return m


def f1_vs_fsae(pf, ps):
    if (pf.session["domain"], ps.session["domain"]) != ("fastf1", "fsae"):
        return None, "needs one FastF1 session and one FSAE session"
    a, b = normalized_metrics(pf), normalized_metrics(ps)
    return (pd.DataFrame({"metric": NORM_METRICS, "fastf1": [a[k] for k in NORM_METRICS],
                          "fsae": [b[k] for k in NORM_METRICS]}), F1_VS_FSAE_NOTE)


def group_comparison(ps: list, by: str):
    """Pool sessions by a metadata field (vehicle, driver, stype, name, run, revision)."""
    if by not in GROUP_FIELDS:
        raise ValueError(f"by must be one of {list(GROUP_FIELDS)}")
    groups: dict[str, list] = {}
    for p in ps:
        if p.session[by]:
            groups.setdefault(p.session[by], []).append(p)
    if len(groups) < 2:
        return None, (f"needs 2+ distinct non-blank {GROUP_FIELDS[by].lower()} values; "
                      "metadata missing or identical")
    rows = []
    for key, members in groups.items():
        times, tops = [], []
        for p in members:
            lt, _ = lap_table(p)
            if lt is not None:
                times += list(lt["lap_time_s"])
            k = data.SPEED_TO_MS.get(_unit(p, "speed"))
            if k and _num(p, "speed"):
                tops.append(float(p.df["speed"].max()) * k * 3.6)
        t = np.array(times)
        rows.append({GROUP_FIELDS[by]: key, "sessions": len(members), "laps": len(t),
                     "best_lap_s": t.min() if len(t) else np.nan,
                     "mean_lap_s": t.mean() if len(t) else np.nan,
                     "lap_time_cv": float(t.std(ddof=1) / t.mean()) if len(t) >= 3 else np.nan,
                     "top_speed_kmh": max(tops) if tops else np.nan})
    return pd.DataFrame(rows), GROUP_NOTE


# ---------- exports (CSV bytes) ----------
ML_METRIC_COLS = ["run_id", "timestamp", "task", "model", "role", "metric", "value", "version",
                  "promoted", "datasets", "start_point"]
HISTORY_COLS = ["run_id", "timestamp", "task", "selected", "version", "promoted", "verdict",
                "improvement", "metric", "reference_model", "reference_value", "best_model",
                "best_value", "datasets", "start_point", "data_period", "reason"]
INSIGHT_COLS = ["session_id", "timestamp", "severity", "kind", "source", "message"]


def _csv(df: pd.DataFrame, cols: list[str]) -> bytes:
    return df.reindex(columns=cols).to_csv(index=False).encode()  # header even when empty


def export_ml_metrics(task: str | None = None) -> bytes:
    sql = ("SELECT m.run_id, r.ts AS timestamp, r.task, m.model, m.role, m.metric, m.value,"
           " r.version, r.promoted, r.datasets, r.start_point FROM ml_metrics m"
           " JOIN ml_runs r ON r.id = m.run_id" + (" WHERE r.task=?" if task else "")
           + " ORDER BY m.run_id, m.rowid")
    with data.db() as con:
        df = pd.DataFrame([dict(r) for r in con.execute(sql, (task,) if task else ())])
    if len(df):
        df["datasets"] = df["datasets"].map(lambda s: ", ".join(json.loads(s)))
        df["promoted"] = df["promoted"].astype(bool)
    return _csv(df, ML_METRIC_COLS)


def export_history(task: str | None = None) -> bytes:
    import ml  # lazy: ml imports analysis
    return _csv(ml.history(task).rename(columns={"run": "run_id", "ts": "timestamp"}), HISTORY_COLS)


def export_insights(sid: str, ins: list[dict]) -> bytes:
    df = pd.DataFrame(ins)
    df["session_id"] = sid
    df["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return _csv(df, INSIGHT_COLS)


def export_alerts(sid: str, ins: list[dict]) -> bytes:
    """Alerts = red and yellow insights only."""
    return export_insights(sid, [i for i in ins if i["severity"] in ("red", "yellow")])
