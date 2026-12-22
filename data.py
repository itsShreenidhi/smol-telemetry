"""Shared data layer: config, SQLite index, CSV ingest, mapping, quality, laps."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import platform
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import yaml

ROOT = Path(__file__).resolve().parent
DOMAINS = ("fastf1", "fsae", "synthetic", "comparison")
LAP_KEYS = ("lap_marks", "lap_length")  # user lap inputs; survive reprocess
SPEED_TO_MS = {"km/h": 1 / 3.6, "kph": 1 / 3.6, "m/s": 1.0, "mph": 0.44704}
FILTERS = ("domain", "vehicle", "driver", "stype", "run", "revision", "name")
UNIT_RE = re.compile(r"^(.*?)\s*[\[(]([^\])]*)[\])]\s*$")
SCHEMAS = ("""CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, domain TEXT, vehicle TEXT, driver TEXT, stype TEXT, run TEXT,
    revision TEXT, name TEXT, raw_path TEXT, processed_path TEXT, rows INTEGER,
    sample_rate REAL, created TEXT, meta TEXT)""",
    """CREATE TABLE IF NOT EXISTS ml_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, task TEXT, selected TEXT, version INTEGER,
    promoted INTEGER, verdict TEXT, reason TEXT, datasets TEXT, new_datasets TEXT,
    start_point TEXT, data_period TEXT, features TEXT, n_train INTEGER, n_test INTEGER,
    reference TEXT, best TEXT, improvement REAL)""",
    """CREATE TABLE IF NOT EXISTS ml_metrics (
    run_id INTEGER, model TEXT, role TEXT, metric TEXT, value REAL)""")


# ---------- config ----------
def environment() -> str:
    """'pi' = Linux on ARM, else 'windows' / 'linux' / OS name."""
    system = platform.system().lower()
    if system == "linux" and platform.machine().lower().startswith(("arm", "aarch")):
        return "pi"
    return system


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def cfg(env: str | None = None) -> dict:
    """config.yaml plus `env` = {name, **default, **env overrides}."""
    with (ROOT / "config.yaml").open(encoding="utf-8") as f:
        c = yaml.safe_load(f)
    name = env or environment()
    e = c["environment"]
    c["env"] = {"name": name, **_merge(e["default"], e.get(name, {}))}
    return c


def data_dir() -> Path:
    """TELEMETRY_DATA_DIR first (tests), then config. Relative = under ROOT."""
    p = Path(os.environ.get("TELEMETRY_DATA_DIR") or cfg()["app"]["data_dir"])
    return p if p.is_absolute() else ROOT / p


# ---------- database (metadata only; telemetry stays in CSV) ----------
@contextmanager
def db():
    d = data_dir()
    d.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(d / "meta.db")
    conn.row_factory = sqlite3.Row
    try:
        for sql in SCHEMAS:
            conn.execute(sql)
        with conn:  # commit on success, rollback on error
            yield conn
    finally:
        conn.close()


def session(sid: str) -> dict | None:
    with db() as con:
        row = con.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
    if row is None:
        return None
    s = dict(row)
    s["meta"] = json.loads(s["meta"])
    return s


# ---------- reading and mapping ----------
def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    try:
        df = pd.read_csv(io.StringIO(text))
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    if df.shape[1] == 1:  # maybe ';' or tab separated; keep sniffed result only if it splits
        try:
            alt = pd.read_csv(io.StringIO(text), sep=None, engine="python")
            if alt.shape[1] > 1:
                df = alt
        except (csv.Error, pd.errors.ParserError):
            pass
    return df


def parse_header(col: str) -> tuple[str, str]:
    """'Speed (km/h)' -> ('Speed', 'km/h')."""
    m = UNIT_RE.match(str(col).strip())
    return (m.group(1), m.group(2).strip()) if m else (str(col).strip(), "")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def auto_map(columns, c: dict | None = None) -> dict[str, str | None]:
    """Source column -> standard channel or None (custom). First column wins a channel."""
    idx: dict[str, str] = {}
    for ch, spec in (c or cfg())["channels"].items():
        for alias in [ch, *spec.get("aliases", [])]:
            idx.setdefault(_norm(alias), ch)
    out: dict[str, str | None] = {}
    taken: set[str] = set()
    for col in columns:
        ch = idx.get(_norm(parse_header(col)[0]))
        if ch in taken:
            ch = None
        if ch:
            taken.add(ch)
        out[col] = ch
    return out


def _coerce(s: pd.Series) -> tuple[pd.Series, int]:
    """Numeric if >=80% of filled cells parse. Returns (series, non-numeric count)."""
    if pd.api.types.is_numeric_dtype(s):
        return s, 0
    num = pd.to_numeric(s, errors="coerce")
    filled, ok = int(s.notna().sum()), int(num.notna().sum())
    if filled and ok / filled >= 0.8:
        return num, filled - ok
    return s, 0


def _build(df, mapping, exclude, c):
    """Raw frame -> (processed frame, provenance, corrupted counts). Never invents data."""
    out, prov, bad = {}, {}, {}
    chans = c["channels"]
    for col in df.columns:
        if col in exclude:
            continue
        name, unit = parse_header(col)
        ch = mapping.get(col)
        s, n_bad = _coerce(df[col])
        if ch == "time":
            if not pd.api.types.is_numeric_dtype(s):  # try datetimes -> seconds from first
                dt = pd.to_datetime(df[col], errors="coerce", format="mixed")
                if dt.notna().any() and dt.notna().sum() >= 0.8 * df[col].notna().sum():
                    s = (dt - dt.dropna().iloc[0]).dt.total_seconds()
                    n_bad = int(df[col].notna().sum() - dt.notna().sum())
            else:
                epoch_ms = bool(s.notna().any() and s.dropna().abs().median() >= 1e11)
                milliseconds = (unit.lower() == "ms" or "millisecond" in unit.lower()
                                or _norm(name) == "timems" or epoch_ms)
                if milliseconds:
                    s = s / 1000
                # UNIX timestamps are absolute wall-clock values; telemetry time is
                # elapsed seconds from the first valid sample.
                if s.notna().any() and s.dropna().abs().median() >= 1e8:
                    s = s - s.dropna().iloc[0]
            unit = "s"
        target = ch or col
        while target in out:  # only possible for custom names
            target += "_dup"
        out[target] = s
        prov[target] = {"source": col, "kind": "measured" if ch else "custom",
                        "unit": unit or (chans[ch].get("unit", "") if ch else "")}
        if n_bad:
            bad[target] = n_bad
    return pd.DataFrame(out), prov, bad


# ---------- quality ----------
def _dt(df: pd.DataFrame) -> np.ndarray | None:
    if "time" not in df or not pd.api.types.is_numeric_dtype(df["time"]):
        return None
    return np.diff(df["time"].dropna().to_numpy(dtype=float))


def sample_rate(df: pd.DataFrame) -> float | None:
    dt = _dt(df)
    pos = dt[dt > 0] if dt is not None else []
    return float(1 / np.median(pos)) if len(pos) else None


def quality(df: pd.DataFrame, bad: dict, c: dict) -> list[dict]:
    """List of {level red|yellow, channel, issue}."""
    issues: list[dict] = []

    def add(level: str, ch: str, msg: str) -> None:
        issues.append({"level": level, "channel": ch, "issue": msg})

    if df.empty:
        add("red", "", "no data rows")
        return issues
    if "time" not in df:
        add("red", "time", "no time channel")
    elif not pd.api.types.is_numeric_dtype(df["time"]):
        add("red", "time", "time is not numeric")
    else:
        if n := int(df["time"].isna().sum()):
            add("yellow", "time", f"{n} missing timestamps")
        dt = _dt(df)
        if (back := int((dt < 0).sum())):
            add("red", "time", f"time not monotonic ({back} backward steps)")
        if (dup := int((dt == 0).sum())):
            add("yellow", "time", f"{dup} duplicate timestamps")
        pos = dt[dt > 0]
        if len(pos):
            med = float(np.median(pos))
            if (gaps := int((pos > 5 * med).sum())):
                add("yellow", "time", f"{gaps} sampling gap(s) over 5x median interval")
            if pos.std() / med > 0.5:
                add("yellow", "time", "irregular sampling interval")
    if (n := int(df.duplicated().sum())):
        add("yellow", "", f"{n} duplicate rows")
    for col in df.columns:
        if col == "time":
            continue
        s = df[col]
        frac = float(s.isna().mean())
        if frac > 0.5:
            add("red", col, f"{frac:.0%} missing")
        elif frac > 0.05:
            add("yellow", col, f"{frac:.0%} missing")
        if col in bad:
            add("yellow", col, f"{bad[col]} non-numeric values")
        if not pd.api.types.is_numeric_dtype(s):
            continue
        rng = c["channels"].get(col, {}).get("range")
        if rng and (n := int(((s < rng[0]) | (s > rng[1])).sum())):
            add("yellow", col, f"{n} values outside range {rng}")
        if col != "lap" and s.notna().sum() > 1 and s.nunique() == 1:
            add("yellow", col, "flat-lined (constant value)")
    return issues


def channel_status(s: dict, c: dict | None = None) -> dict:
    """Per standard channel: measured | derived | excluded | unavailable; plus custom names."""
    c = c or cfg()
    meta = s["meta"]
    prov = meta["provenance"]
    excluded = {meta["mapping"].get(col) for col in meta["exclude"]}
    status = {ch: prov[ch]["kind"] if ch in prov
              else "excluded" if ch in excluded else "unavailable"
              for ch in c["channels"]}
    return {"channels": status,
            "custom": [n for n, p in prov.items() if p["kind"] == "custom"]}


# ---------- import ----------
def _path(rel: str) -> Path:
    p = data_dir() / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _process(raw: bytes, processed_rel: str, mapping, exclude, filename: str, c: dict,
             derived: dict | None = None):
    """Build + write processed CSV. mapping=None -> auto map. Returns row fields."""
    df = read_csv_bytes(raw)
    mapping = auto_map(list(df.columns), c) if mapping is None else mapping
    out, prov, bad = _build(df, mapping, set(exclude), c)
    for ch, note in (derived or {}).items():  # source-declared derived channels
        if ch in prov:
            prov[ch].update(kind="derived", note=note)
    issues = quality(out, bad, c)
    out.to_csv(_path(processed_rel), index=False)
    meta = {"filename": filename, "mapping": mapping, "exclude": sorted(exclude),
            "provenance": prov, "issues": issues, "corrupted": bad, "derived": derived or {}}
    return len(out), sample_rate(out), meta


def import_bytes(raw: bytes, filename: str, domain: str, sid: str | None = None, *,
                 vehicle: str = "", driver: str = "", stype: str = "", run: str = "",
                 revision: str = "", name: str = "",
                 derived: dict | None = None) -> str:
    """Store raw bytes untouched, write processed CSV, index it. Returns session id."""
    if domain not in DOMAINS:
        raise ValueError(f"domain must be one of {DOMAINS}")
    sid = sid or f"{domain}-{hashlib.sha1(raw).hexdigest()[:8]}"
    if session(sid):
        return sid
    raw_rel, proc_rel = f"{domain}/raw/{sid}.csv", f"{domain}/processed/{sid}.csv"
    _path(raw_rel).write_bytes(raw)
    rows, rate, meta = _process(raw, proc_rel, None, (), filename, cfg(), derived)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with db() as con:
        con.execute("INSERT INTO sessions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (sid, domain, vehicle, driver, stype, run, revision, name,
                     raw_rel, proc_rel, rows, rate, now, json.dumps(meta)))
    return sid


def reprocess(sid: str, mapping: dict[str, str | None], exclude=()) -> None:
    """Re-derive processed CSV from the untouched raw file with a corrected mapping."""
    s = session(sid)
    if s is None:
        raise KeyError(sid)
    raw = (data_dir() / s["raw_path"]).read_bytes()
    rows, rate, meta = _process(raw, s["processed_path"], mapping, exclude,
                                s["meta"]["filename"], cfg(), s["meta"].get("derived"))
    meta.update({k: s["meta"][k] for k in LAP_KEYS if k in s["meta"]})
    with db() as con:
        con.execute("UPDATE sessions SET rows=?, sample_rate=?, meta=? WHERE id=?",
                    (rows, rate, json.dumps(meta), sid))


# ---------- sessions ----------
def sessions(domain: str | None = None, **where) -> list[dict]:
    """Sessions filtered by domain/vehicle/driver/stype/run/revision/name (blank = no filter)."""
    f = {"domain": domain, **where}
    if bad := set(f) - set(FILTERS):
        raise ValueError(f"unknown filter {sorted(bad)}")
    f = {k: v for k, v in f.items() if v}
    sql = "SELECT * FROM sessions" + (" WHERE " + " AND ".join(f"{k}=?" for k in f) if f else "")
    with db() as con:
        rows = con.execute(sql + " ORDER BY created, id", tuple(f.values())).fetchall()
    return [{**dict(r), "meta": json.loads(r["meta"])} for r in rows]


def update_meta(sid: str, **kv) -> None:
    s = session(sid)
    if s is None:
        raise KeyError(sid)
    s["meta"].update(kv)
    with db() as con:
        con.execute("UPDATE sessions SET meta=? WHERE id=?", (json.dumps(s["meta"]), sid))


# ---------- numerics: optional C++ (cpp/accel.cpp), Python reference always available ----------
@lru_cache(maxsize=1)
def _load_accel():
    import importlib.machinery
    import importlib.util
    for d in (ROOT / "cpp" / "build", ROOT / "cpp" / "build" / "Release", ROOT / "cpp"):
        for suffix in importlib.machinery.EXTENSION_SUFFIXES:
            f = d / f"accel{suffix}"
            if f.exists():
                try:
                    spec = importlib.util.spec_from_file_location("accel", f)
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    return mod
                except ImportError:  # wrong Python/arch build: use the reference
                    return None
    return None


def cpp_module():
    """Compiled module, or None if absent or disabled (TELEMETRY_NO_CPP, features.cpp: off)."""
    if os.environ.get("TELEMETRY_NO_CPP") or cfg()["environment"]["features"].get("cpp") == "off":
        return None
    return _load_accel()


def _pair(y, t) -> tuple[np.ndarray, np.ndarray]:
    y, t = np.asarray(y, float), np.asarray(t, float)
    if y.ndim != 1 or y.shape != t.shape:
        raise ValueError("y and t must be 1-D arrays of the same length")
    return y, t


def smooth_ref(y, window: int) -> np.ndarray:
    return pd.Series(np.asarray(y, float)).rolling(window, center=True, min_periods=1).mean().to_numpy()


def cumtrapz_ref(y, t) -> np.ndarray:
    y, t = _pair(y, t)
    if len(y) == 0:
        return y.copy()
    return np.r_[0.0, np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(t))]


def gradient_ref(y, t) -> np.ndarray:
    y, t = _pair(y, t)
    if len(y) < 2:
        raise ValueError("gradient needs at least 2 samples")
    return np.gradient(y, t)


def smooth(y, window: int = 5) -> np.ndarray:
    """Centered moving average (odd window, truncated at the edges). Derived data."""
    y = np.asarray(y, float)
    if y.ndim != 1 or window < 1 or window % 2 == 0:
        raise ValueError("y must be 1-D and window a positive odd integer")
    m = cpp_module()
    return m.moving_average(y, window) if m and not np.isnan(y).any() else smooth_ref(y, window)


def cumtrapz(y, t) -> np.ndarray:
    y, t = _pair(y, t)
    m = cpp_module()
    ok = m and not (np.isnan(y).any() or np.isnan(t).any())
    return m.cumtrapz(y, t) if ok else cumtrapz_ref(y, t)


def gradient(y, t) -> np.ndarray:
    """Same as np.gradient(y, t); uses C++ only when no NaNs are present."""
    y, t = _pair(y, t)
    m = cpp_module()
    ok = m and len(y) >= 2 and not (np.isnan(y).any() or np.isnan(t).any())
    return m.gradient(y, t) if ok else gradient_ref(y, t)


# ---------- laps ----------
@dataclass
class Prepared:
    sid: str
    df: pd.DataFrame
    prov: dict
    issues: list
    lap_method: str  # manual | measured | gps | speed | none
    lap_note: str    # why no laps, else ""
    derived: list
    session: dict

    @property
    def laps(self) -> int:
        if "lap" not in self.df:
            return 0
        lap = self.df["lap"]
        return int(lap[lap > 0].nunique())


def _lap_from_marks(t: np.ndarray, marks: list[float]) -> np.ndarray:
    """Lap i between marks[i-1] and marks[i]; before first / after last mark = 0."""
    lap = np.searchsorted(marks, t, side="right")
    return np.where(lap >= len(marks), 0, lap)


def _gps_marks(df: pd.DataFrame, radius: float, min_lap: float) -> list[float]:
    """Start = first valid fix; crossing = closest approach within each start-zone visit."""
    ok = df["lat"].notna() & df["lon"].notna()
    if not ok.any():
        return []
    i0 = ok.idxmax()
    lat0, lon0 = df["lat"][i0], df["lon"][i0]
    # ponytail: flat-earth metres, fine at track scale
    x = (df["lon"] - lon0) * np.cos(np.radians(lat0)) * 111_320
    y = (df["lat"] - lat0) * 111_320
    d = np.hypot(x, y).to_numpy()
    t = df["time"].to_numpy(float)
    edges = np.diff(np.r_[0, (d < radius).astype(int), 0])
    marks: list[float] = []
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if b == len(d):  # visit touches last sample: crossing unknown
            continue
        tt = t[a + int(np.argmin(d[a:b]))]
        if not marks or tt - marks[-1] >= min_lap:
            marks.append(float(tt))
    return marks


def prepare(sid: str) -> Prepared:
    """Processed data + lap numbers (derived unless measured). Never invents measurements."""
    s = session(sid)
    if s is None:
        raise KeyError(sid)
    c, meta = cfg(), s["meta"]
    df = pd.read_csv(data_dir() / s["processed_path"])
    prov = {k: dict(v) for k, v in meta["provenance"].items()}
    derived: list[str] = []

    def numeric(ch: str) -> bool:
        return ch in df and pd.api.types.is_numeric_dtype(df[ch])

    t_ok = (len(df) > 1 and numeric("time") and bool(df["time"].notna().all())
            and bool((np.diff(df["time"]) >= 0).all()))
    k = SPEED_TO_MS.get(prov.get("speed", {}).get("unit", "").lower())
    integ = None
    if t_ok and k and numeric("speed") and df["speed"].notna().all():
        integ = cumtrapz(df["speed"] * k, df["time"])
        if "distance" not in df:
            df["distance"] = integ
            prov["distance"] = {"source": "integrated speed", "kind": "derived", "unit": "m"}
            derived.append("distance")

    method, lap, notes = "none", None, []
    marks = sorted(meta.get("lap_marks") or [])
    if marks:
        if len(marks) < 2:
            notes.append("need 2+ manual marks")
        elif not t_ok:
            notes.append("time unusable for manual marks")
        else:
            method, lap = "manual", _lap_from_marks(df["time"].to_numpy(float), marks)
    if method == "none" and "lap" in df and df["lap"].notna().any():
        method = "measured"
    if method == "none":
        if not t_ok or not {"lat", "lon"} <= set(df):
            notes.append("GPS needs lat, lon and monotonic time")
        else:
            m = _gps_marks(df, c["laps"]["gps_radius_m"], c["laps"]["min_lap_s"])
            if len(m) >= 2:
                method, lap = "gps", _lap_from_marks(df["time"].to_numpy(float), m)
            else:
                notes.append("GPS found fewer than 2 start/finish crossings")
    if method == "none":
        length = meta.get("lap_length")
        if not length:
            notes.append("no lap length for speed integration")
        elif integ is None:
            notes.append("speed integration needs speed (known unit), time and no gaps")
        elif (n := int(integ[-1] // length)) < 1:
            notes.append("integrated distance shorter than one lap")
        else:
            idx = (integ // length).astype(int) + 1
            method, lap = "speed", np.where(idx > n, 0, idx)
    if lap is not None:
        df["lap"] = lap
        prov["lap"] = {"source": method, "kind": "derived", "unit": ""}
        derived.append("lap")
    return Prepared(sid, df, prov, meta["issues"], method,
                    "; ".join(notes) if method == "none" else "", derived, s)


# ---------- FastF1 (optional dependency; own domain, never mixed with FSAE) ----------
# Stored as: vehicle = season, name = event, stype = session code, driver = driver code.
def _fastf1():
    if cfg()["environment"]["features"].get("fastf1") == "off":
        raise RuntimeError("fastf1 is disabled in config.yaml")
    try:
        import fastf1
    except ImportError as e:
        raise RuntimeError("fastf1 not installed: pip install fastf1") from e
    return fastf1


def _slug(x) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", str(x)).strip("-")


def f1_events(year: int) -> list[str]:
    return [str(n) for n in _fastf1().get_event_schedule(year, include_testing=False)["EventName"]]


def f1_sid(year: int, event: str, sess: str, driver: str) -> str:
    return f"fastf1-{year}_{_slug(event)}_{_slug(sess)}_{_slug(driver).upper()}"


def load_fastf1(year: int, event: str, sess: str, driver: str) -> str:
    """Download (needs network) or return the stored session. Returns session id."""
    driver = driver.strip().upper()
    sid = f1_sid(year, event, sess, driver)
    if session(sid):  # stored sessions work offline, without fastf1 installed
        return sid
    ff1 = _fastf1()
    cache = data_dir() / "fastf1" / "raw" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    ff1.Cache.enable_cache(str(cache))
    ses = ff1.get_session(year, event, sess)
    ses.load(weather=False, messages=False)
    not_loaded = getattr(getattr(ff1, "exceptions", None), "DataNotLoadedError", None)
    if not_loaded is None:
        not_loaded = ff1.core.DataNotLoadedError
    try:
        laps = ses.laps.pick_drivers(driver)
    except not_loaded as e:
        raise RuntimeError(
            "FastF1 could not load lap timing data. F1 now requires an authenticated F1 TV "
            "Access subscription (or higher) for archived timing data. This app server has no "
            "F1 account credentials configured. Configure FastF1 authentication, then retry; "
            "if authentication is already configured, check the server log for sign-in or API errors."
        ) from e
    if laps.empty:
        raise ValueError(f"no laps for driver {driver} in {year} {event} {sess}")
    frames = []
    for _, lap in laps.iterlaps():
        car = lap.get_car_data().add_distance()
        frames.append(pd.DataFrame({
            "time": car["SessionTime"].dt.total_seconds(), "speed": car["Speed"],
            "rpm": car["RPM"], "gear": car["nGear"], "throttle": car["Throttle"],
            "brake": car["Brake"].astype(int), "distance": car["Distance"],
            "lap": int(lap["LapNumber"]), "DRS": car["DRS"]}))
    df = pd.concat(frames).sort_values("time").drop_duplicates("time")
    sec = lambda col: laps[col].dt.total_seconds()  # NaT -> NaN, never filled
    lf = f"fastf1/raw/{sid}_laps.csv"
    pd.DataFrame({
        "lap": laps["LapNumber"].astype(int), "lap_time_s": sec("LapTime"),
        "s1_s": sec("Sector1Time"), "s2_s": sec("Sector2Time"), "s3_s": sec("Sector3Time"),
        "compound": laps["Compound"], "stint": laps["Stint"], "tyre_life": laps["TyreLife"],
        "accurate": laps["IsAccurate"]}).to_csv(_path(lf), index=False)
    import_bytes(df.to_csv(index=False).encode(), f"{sid}.csv", "fastf1", sid,
                 vehicle=str(year), driver=driver, stype=sess, name=event,
                 derived={"distance": "fastf1 add_distance (integrated speed, resets each lap)"})
    update_meta(sid, laps_file=lf)
    return sid


def f1_laps(sid: str) -> pd.DataFrame | None:
    """Official lap/sector times, compounds, stint, tyre life, accuracy flag."""
    s = session(sid)
    rel = s["meta"].get("laps_file") if s else None
    return pd.read_csv(data_dir() / rel) if rel else None


# ---------- OpenF1 (free historical F1 data; no F1 TV account) ----------
OPENF1_API = "https://api.openf1.org/v1"
_OPENF1_HTTP = requests.Session()
_OPENF1_HTTP.mount("https://", HTTPAdapter(max_retries=Retry(
    total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504),
    allowed_methods=frozenset({"GET"}), respect_retry_after_header=True)))


def _openf1_get(endpoint: str, **params) -> list[dict]:
    """Read one OpenF1 endpoint. Historical API access is unauthenticated."""
    response = _OPENF1_HTTP.get(f"{OPENF1_API}/{endpoint}", params=params, timeout=(5, 45))
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list):
        raise RuntimeError(f"OpenF1 returned an unexpected response for {endpoint}")
    return rows


def openf1_events(year: int) -> list[dict]:
    return _openf1_get("meetings", year=year)


def openf1_sessions(meeting_key: int) -> list[dict]:
    return _openf1_get("sessions", meeting_key=int(meeting_key))


def openf1_drivers(session_key: int) -> list[dict]:
    return _openf1_get("drivers", session_key=int(session_key))


def load_openf1(year: int, meeting: dict, sess: dict, driver: dict) -> str:
    """Import historical OpenF1 lap and car data into the existing F1 views."""
    session_key = int(sess["session_key"])
    driver_number = int(driver["driver_number"])
    sid = (f"openf1-{year}-{meeting['meeting_key']}-{session_key}-"
           f"{driver_number}")
    if session(sid):
        return sid

    cars = pd.DataFrame(_openf1_get(
        "car_data", session_key=session_key, driver_number=driver_number))
    laps = pd.DataFrame(_openf1_get(
        "laps", session_key=session_key, driver_number=driver_number))
    if cars.empty or laps.empty:
        raise ValueError("OpenF1 has no car telemetry or lap timing for that driver/session.")
    try:
        stints = pd.DataFrame(_openf1_get(
            "stints", session_key=session_key, driver_number=driver_number))
    except requests.RequestException:
        stints = pd.DataFrame()

    cars["_date"] = pd.to_datetime(cars["date"], utc=True, errors="coerce")
    cars = cars.dropna(subset=["_date"]).sort_values("_date").reset_index(drop=True)
    laps["_start"] = pd.to_datetime(laps["date_start"], utc=True, errors="coerce")
    laps = laps.dropna(subset=["_start"]).sort_values("_start").reset_index(drop=True)
    if cars.empty or laps.empty:
        raise ValueError("OpenF1 returned no usable timestamps for this driver/session.")
    origin = pd.to_datetime(sess["date_start"], utc=True)
    car_seconds = (cars["_date"] - origin).dt.total_seconds().to_numpy(float)
    lap_seconds = (laps["_start"] - origin).dt.total_seconds().to_numpy(float)
    lap_idx = np.searchsorted(lap_seconds, car_seconds, side="right") - 1
    lap_numbers = laps["lap_number"].to_numpy(int)
    out_lap = np.where(lap_idx >= 0, lap_numbers[np.maximum(lap_idx, 0)], 0)
    speed = pd.to_numeric(cars.get("speed", 0), errors="coerce").fillna(0).to_numpy(float)
    frame = pd.DataFrame({
        "time": car_seconds,
        "speed": speed,
        "rpm": pd.to_numeric(cars.get("rpm"), errors="coerce"),
        "gear": pd.to_numeric(cars.get("n_gear"), errors="coerce"),
        "throttle": pd.to_numeric(cars.get("throttle"), errors="coerce"),
        "brake": pd.to_numeric(cars.get("brake"), errors="coerce"),
        "lap": out_lap,
        "DRS": pd.to_numeric(cars.get("drs"), errors="coerce"),
    })
    dt = frame.groupby("lap", sort=False)["time"].diff().fillna(0).clip(lower=0)
    prev_speed = frame.groupby("lap", sort=False)["speed"].shift().fillna(frame["speed"])
    frame["distance"] = (0.5 * (prev_speed + frame["speed"]) / 3.6 * dt
                          ).groupby(frame["lap"], sort=False).cumsum()

    stint_by_lap = {}
    if not stints.empty:
        for item in stints.to_dict("records"):
            for lap_no in range(int(item.get("lap_start") or 0),
                                int(item.get("lap_end") or -1) + 1):
                stint_by_lap[lap_no] = item
    durations = pd.to_numeric(laps.get("lap_duration"), errors="coerce")
    official = pd.DataFrame({
        "lap": pd.to_numeric(laps["lap_number"], errors="coerce").astype("Int64"),
        "lap_time_s": durations,
        "s1_s": pd.to_numeric(laps.get("duration_sector_1"), errors="coerce"),
        "s2_s": pd.to_numeric(laps.get("duration_sector_2"), errors="coerce"),
        "s3_s": pd.to_numeric(laps.get("duration_sector_3"), errors="coerce"),
        "compound": [stint_by_lap.get(int(n), {}).get("compound") for n in laps["lap_number"]],
        "stint": [stint_by_lap.get(int(n), {}).get("stint_number") for n in laps["lap_number"]],
        "tyre_life": [stint_by_lap.get(int(n), {}).get("tyre_age_at_start") for n in laps["lap_number"]],
        "accurate": durations.notna() & ~laps.get("is_pit_out_lap", pd.Series(False, index=laps.index)).fillna(False),
    })
    lf = f"fastf1/raw/{sid}_laps.csv"
    official.to_csv(_path(lf), index=False)
    code = str(driver.get("name_acronym") or driver_number).upper()
    import_bytes(frame.to_csv(index=False).encode(), f"{sid}.csv", "fastf1", sid,
                 vehicle=str(year), driver=code,
                 stype=str(sess.get("session_name") or sess.get("session_type") or ""),
                 name=str(meeting.get("meeting_name") or ""),
                 derived={"distance": "OpenF1 speed integration"})
    update_meta(sid, laps_file=lf)
    return sid


# ---------- synthetic data (domain "synthetic" only) ----------
DEMOS = [  # (make_synthetic arguments, session metadata)
    (dict(laps=20, seed=1, labels=True, anomalies=(6, 14)),
     dict(vehicle="DEMO-A", driver="Alex", stype="Practice", name="Demo practice", run="1")),
    (dict(laps=12, seed=2),
     dict(vehicle="DEMO-B", driver="Sam", stype="Qualifying", name="Demo qualifying", run="1",
          revision="rev2")),
    (dict(laps=12, seed=3, labels=True, anomalies=(5,)),
     dict(vehicle="DEMO-A", driver="Alex", stype="Endurance", name="Demo endurance", run="2",
          revision="rev1")),
]


def make_synthetic(laps: int = 12, hz: float = 10, seed: int = 0, anomalies: tuple = (),
                   labels: bool = False, tail_s: float = 10.0) -> bytes:
    """Elliptical-track session as CSV bytes (hz >= 10 so the 3 Hz vibration is resolvable).
    Anomalous laps (0-based) get a coolant spike and 4x vibration. Header names vary on purpose."""
    rng = np.random.default_rng(seed)
    pace = np.clip(1 + rng.normal(0, 0.02, laps), 0.94, 1.08)  # per-lap lap-time factor
    a = np.linspace(0, 2 * np.pi, 2001)
    length = float(np.hypot(np.diff(0.002 * np.cos(a)) * 111_320 * np.cos(np.radians(12.0)),
                            np.diff(0.001 * np.sin(a)) * 111_320).sum())  # metres, matches lat/lon below
    cols: dict[str, list] = {k: [] for k in ("t", "th", "lap", "T")}
    clock = 0.0
    for i in range(laps + 1):  # last pass is a partial lap so the final crossing is not the last sample
        p = min(i, laps - 1)
        n_full = int(round(60.0 * pace[p] * hz))
        n = n_full if i < laps else int(round(tail_s * hz))
        k = np.arange(n)
        cols["t"].append(clock + k / hz)
        cols["th"].append(2 * np.pi * k / n_full)
        cols["lap"].append(np.full(n, i))
        cols["T"].append(np.full(n, n_full / hz))
        clock += n / hz
    t, th, lap, T = (np.concatenate(cols[k]) for k in ("t", "th", "lap", "T"))
    noise = lambda s: rng.normal(0, s, len(t))
    speed_ms = length / T * (1 + 0.3 * np.sin(2 * th))
    bad = np.isin(lap, [x for x in anomalies if 0 <= x < laps])
    kk = np.clip(1 + lap / max(laps - 1, 1), 1, None) * 0.4  # vibration amplitude grows lap by lap
    lap_pos = (t - np.array([t[lap == v][0] for v in range(laps + 1)])[lap]) / T  # 0..1 within lap
    cool = 82 + 0.02 * t + np.sin(0.05 * t) + noise(0.1) + bad * 25 * np.sin(np.pi * np.clip(lap_pos, 0, 1))
    vib = kk * (1 + 3 * bad) * np.sin(2 * np.pi * 3 * t) + noise(0.05)
    brake = np.where(np.cos(2 * th) < -0.85, 10 + 40 * (-np.cos(2 * th) - 0.85) / 0.15, 0.0)
    df = pd.DataFrame({
        "Time [s]": t.round(3),
        "GPS Latitude": (12.0 + 0.001 * np.sin(th)).round(7),
        "GPS Longitude": (77.0 + 0.002 * np.cos(th)).round(7),
        "Speed (km/h)": (speed_ms * 3.6 + noise(0.3)).round(3),
        "Throttle Pos (%)": np.clip(55 + 60 * np.cos(2 * th) + noise(1), 0, 100).round(2),
        "Brake Pressure": brake.round(2),
        "Steering Angle (deg)": (90 * np.sin(th) + noise(1)).round(2),
        "Accel X (g)": (gradient(speed_ms, t) / 9.80665 + noise(0.01)).round(4),
        "Lat Accel (g)": (1.2 * np.cos(th) ** 4 + noise(0.02)).round(4),
        "Engine RPM": (2500 + 90 * speed_ms * 3.6 + noise(20)).round(0),
        "Coolant Temp (C)": cool.round(2),
        "Vibration (g)": vib.round(4),
        "Strain Gauge 1 [ue]": (150 * np.sin(th) + noise(5)).round(2)})
    if labels:
        df["anomaly_label"] = bad.astype(int)
    return df.to_csv(index=False).encode()


def create_demo() -> list[str]:
    """Import the demo sessions (deterministic, idempotent). Returns session ids."""
    return [import_bytes(make_synthetic(**p), f"{m['name'].replace(' ', '_')}.csv", "synthetic", **m)
            for p, m in DEMOS]
