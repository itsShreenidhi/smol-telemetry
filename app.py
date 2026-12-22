"""Streamlit UI: launcher -> mode -> dashboard. State lives in session_state only."""
from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st

import analysis
import data
import hardware
import ml

MODULES = ["FASTF1", "FSAE", "COMPARISON LAB"]
MODES = ["Offline", "Live", "Hybrid"]
VIEWS = ["Data", "Plots", "Laps", "Sectors", "Braking", "Cornering", "Thermal",
         "Vibration", "Correlation", "Reference lap", "Insights", "ML", "Export"]
COMPARISONS = ["F1 vs FSAE", "ML model comparison", "FSAE comparison"]
SEVERITIES = ["red", "yellow", "green"]
STYPES = ["Practice", "Qualifying", "Endurance"]
TABLES = {"Laps": analysis.lap_table, "Sectors": analysis.sector_times,
          "Braking": analysis.braking_events, "Cornering": analysis.cornering_events,
          "Thermal": analysis.thermal, "Vibration": analysis.vibration,
          "Correlation": analysis.correlation}
LIVE_VIEWS = set(TABLES) | {"Data", "Plots", "Reference lap", "Insights", "Pace", "ML", "Export"}
COMPARE_LIVE = {"F1 vs FSAE", "ML model comparison", "FSAE comparison"}
DOMAIN = {"FSAE": "fsae", "FASTF1": "fastf1"}
F1_SESSIONS = ["R", "Q", "S", "SQ", "SS", "FP1", "FP2", "FP3"]
PICKERS = {"fsae": [("Vehicle", "vehicle"), ("Driver", "driver"), ("Type", "stype"),
                    ("Session", "name"), ("Run", "run")],
           "fastf1": [("Season", "vehicle"), ("Event", "name"), ("Session", "stype"),
                      ("Driver", "driver")]}


def go(screen: str, **state) -> None:
    st.session_state.update(screen=screen, view=None, **state)


def to_dashboard() -> None:
    go("dashboard", mode=st.session_state.mode_choice)


def launcher(c: dict) -> None:
    st.title(c["app"]["title"])
    for col, m in zip(st.columns(len(MODULES)), MODULES):
        col.button(m, width="stretch", on_click=go, args=("mode",),
                   kwargs={"module": m})


def mode_screen(c: dict) -> None:
    st.title(st.session_state.module)
    st.radio("Mode", MODES, index=MODES.index(c["app"]["default_mode"]),
             key="mode_choice", horizontal=True)
    left, right = st.columns(2)
    left.button("Back", on_click=go, args=("launcher",))
    right.button("Continue", type="primary", on_click=to_dashboard)


def import_form() -> None:
    with st.expander("Import CSV"), st.form("import"):
        f = st.file_uploader("Telemetry CSV", type="csv")
        a, b, c = st.columns(3)
        vehicle, driver = a.text_input("Vehicle"), b.text_input("Driver")
        stype = c.selectbox("Session type", STYPES)
        a, b, c = st.columns(3)
        name, run, rev = a.text_input("Session name"), b.text_input("Run"), c.text_input("Revision")
        if st.form_submit_button("Import") and f:
            sid = data.import_bytes(f.getvalue(), f.name, "fsae", vehicle=vehicle,
                                    driver=driver, stype=stype, run=run, revision=rev,
                                    name=name or f.name)
            st.success(f"Imported {sid}")


def pick(label: str, key: str, rows: list[dict]) -> list[dict]:
    """Sidebar selectbox over distinct values of `key`; returns the matching rows."""
    v = st.sidebar.selectbox(label, sorted({r[key] for r in rows}),
                             format_func=lambda x: x or "(blank)")
    return [r for r in rows if r[key] == v]


def lap_controls(p: data.Prepared) -> None:
    meta = p.session["meta"]
    with st.expander("Laps"):
        st.write(f"Method: **{p.lap_method}**" + (f" — {p.lap_note}" if p.lap_note else ""))
        txt = st.text_input("Manual lap boundaries (s, comma-separated)",
                            ", ".join(map(str, meta.get("lap_marks", []))), key=f"marks_{p.sid}")
        length = st.number_input("Lap length for speed integration (m)", min_value=0.0,
                                 value=float(meta.get("lap_length") or 0), key=f"len_{p.sid}")
        if st.button("Save lap settings", key=f"save_{p.sid}"):
            try:
                marks = sorted(float(x) for x in txt.split(",") if x.strip())
            except ValueError:
                st.error("Lap boundaries must be numbers.")
                return
            data.update_meta(p.sid, lap_marks=marks, lap_length=length or None)
            st.rerun()


def f1_download() -> None:
    with st.expander("Download historical F1 data (OpenF1 · free, no F1 TV subscription)"):
        st.caption("Free historical sessions from 2023 onward. Live data is not included.")
        year = int(st.number_input("Season", 2023, date.today().year, date.today().year - 1,
                                   key="of_year"))
        if st.button("List events", key="of_list_events_btn"):
            try:
                st.session_state.of_event_options = (year, data.openf1_events(year))
            except Exception as e:
                st.error(str(e))
        got = st.session_state.get("of_event_options")
        if got and got[0] == year:
            meetings = got[1]
            if not meetings:
                st.info(f"OpenF1 has no events listed for {year} yet.")
            else:
                meeting = st.selectbox(
                    "Event", meetings,
                    format_func=lambda m: f"{m['meeting_name']} · {m['country_name']}",
                    key="of_meeting")
                if st.button("Load sessions", key="of_load_sessions"):
                    try:
                        st.session_state.of_sessions = (
                            meeting["meeting_key"], data.openf1_sessions(meeting["meeting_key"]))
                    except Exception as e:
                        st.error(str(e))
                got_sessions = st.session_state.get("of_sessions")
                if got_sessions and got_sessions[0] == meeting["meeting_key"]:
                    sessions = got_sessions[1]
                    if not sessions:
                        st.info("OpenF1 has no sessions listed for this event yet.")
                    else:
                        sess = st.selectbox(
                            "Session", sessions,
                            format_func=lambda s: f"{s['session_name']} · {s['date_start'][:10]}",
                            key="of_session")
                        if st.button("Load drivers", key="of_load_drivers"):
                            try:
                                st.session_state.of_drivers = (
                                    sess["session_key"], data.openf1_drivers(sess["session_key"]))
                            except Exception as e:
                                st.error(str(e))
                        got_drivers = st.session_state.get("of_drivers")
                        if got_drivers and got_drivers[0] == sess["session_key"]:
                            drivers = got_drivers[1]
                            if not drivers:
                                st.info("OpenF1 has no driver data for this session yet.")
                            else:
                                driver = st.selectbox(
                                    "Driver", drivers,
                                    format_func=lambda d: f"{d.get('name_acronym') or d['driver_number']} · "
                                                          f"{d.get('full_name') or d.get('team_name', '')}",
                                    key="of_driver")
                                if st.button("Download session", type="primary", key="of_download"):
                                    try:
                                        with st.spinner("Downloading free historical data from OpenF1..."):
                                            sid = data.load_openf1(year, meeting, sess, driver)
                                        st.success(f"Stored {sid}")
                                    except Exception as e:
                                        st.error(str(e))


def session_panel(domain: str) -> data.Prepared | None:
    import_form() if domain == "fsae" else f1_download()
    rows = data.sessions(domain)
    if domain == "fsae" and st.sidebar.checkbox("Include synthetic test data", key="inc_synth"):
        rows = rows + data.sessions("synthetic")
    if not rows:
        st.info("Import a telemetry CSV to begin." if domain == "fsae"
                else "Download a session to begin; stored sessions work offline.")
        return None
    for label, key in PICKERS[domain]:
        rows = pick(label, key, rows)
    p = data.prepare(rows[0]["id"])
    lap_controls(p)
    return p


def show_table(df: pd.DataFrame | None, note: str, index: bool = False) -> None:
    if df is None:
        st.warning(note)
        return
    st.caption(note)
    st.dataframe(df, hide_index=not index)


def data_view(p: data.Prepared) -> None:
    s, meta = p.session, p.session["meta"]
    st.dataframe(pd.DataFrame(data.channel_status(s)["channels"].items(),
                              columns=["channel", "status"]), hide_index=True)
    maps = meta["mapping"]
    ed = st.data_editor(
        pd.DataFrame({"source": list(maps), "channel": [m or "" for m in maps.values()],
                      "exclude": [k in meta["exclude"] for k in maps]}),
        column_config={"channel": st.column_config.SelectboxColumn(
            options=[""] + list(data.cfg()["channels"]))},
        disabled=["source"], hide_index=True, key=f"map_{p.sid}")
    if st.button("Apply mapping", key=f"apply_{p.sid}"):
        data.reprocess(p.sid, {r.source: r.channel or None for r in ed.itertuples()},
                       [r.source for r in ed.itertuples() if r.exclude])
        st.rerun()


def plots_view(p: data.Prepared) -> None:
    df = p.df
    if "time" not in df:
        st.warning("missing channel(s): time")
        return
    cols = [c for c in df.columns if c not in ("time", "lap") and pd.api.types.is_numeric_dtype(df[c])]
    pick = st.multiselect("Channels", cols, default=cols[:1], key=f"pl_ch_{p.sid}")
    x = st.radio("X axis", ["time"] + (["distance"] if "distance" in df else []),
                 horizontal=True, key=f"pl_x_{p.sid}")
    w = int(st.number_input("Smoothing window (odd samples; 1 = off)", 1, 101, 1, step=2,
                            key=f"pl_w_{p.sid}")) | 1
    y = pick
    if w > 1 and pick:
        df = df.assign(**{f"{c} (smoothed)": data.smooth(df[c].to_numpy(float), w) for c in pick})
        y = [f"{c} (smoothed)" for c in pick]
    if "lap" in df and (df["lap"] > 0).any():
        laps = sorted(int(v) for v in df.loc[df["lap"] > 0, "lap"].unique())
        sel = st.multiselect("Laps", laps, default=laps, key=f"pl_lap_{p.sid}")
        df = df[df["lap"].isin(sel)]
    if pick:
        st.plotly_chart(px.line(df, x=x, y=y), width="stretch")
        st.caption(", ".join(f"{c}: {p.prov[c]['kind']}" for c in pick if c in p.prov)
                   + (" · smoothed = derived (moving average)" if w > 1 else ""))


def _laps(p: data.Prepared) -> list[int]:
    return sorted(int(v) for v in p.df["lap"].dropna().unique() if v > 0) if "lap" in p.df else []


def ml_view(p: data.Prepared) -> None:
    c = data.cfg()
    names = session_names(data.sessions(p.session["domain"]))
    task = st.radio("Task", list(c["ml"]["tasks"]), horizontal=True, key="ml_task")
    sel = st.multiselect("Training sessions", list(names), default=list(names),
                         format_func=names.get, key=f"ml_sel_{p.session['domain']}")
    mode = st.radio("Model", ["Automatic"] + ml.available(task, c), horizontal=True, key="ml_model")
    left, right = st.columns(2)
    train_ok = c["env"]["allow_training"]
    if left.button("Compare", key="ml_cmp"):
        try:
            st.session_state.ml_compare = ml.compare_models(
                task, sel, None if mode == "Automatic" else [mode])
        except ValueError as e:
            st.warning(str(e))
    if right.button("Calculate Now", type="primary", disabled=not train_ok, key="ml_calc"):
        try:
            st.session_state.ml_result = ml.calculate_now(
                task, sel, "auto" if mode == "Automatic" else mode)
        except ValueError as e:
            st.warning(str(e))
    if not train_ok:
        st.caption("Training is disabled on this device; train on the Windows machine.")
    if got := st.session_state.get("ml_compare"):
        st.caption(f"Same split for every model: {got[1]['n_train']} train / {got[1]['n_test']} test "
                   f"laps, {len(got[1]['features'])} features. Not stored.")
        st.dataframe(got[0], hide_index=True)
    r = st.session_state.get("ml_result")
    if r and r["task"] == task:
        st.write(f"**{r['verdict']}** · promoted: {r['promoted']} · {r['reason']}")
        st.caption(f"datasets: {', '.join(r['datasets'])} · new: {', '.join(r['new_datasets']) or 'none'}"
                   f" · start: {r['start_point'] or 'n/a'} · period: {r['data_period']}")
        st.dataframe(pd.DataFrame(r["table"]), hide_index=True)
    st.subheader("History")
    h = ml.history(task)
    st.dataframe(h, hide_index=True) if len(h) else st.write("No runs yet.")
    st.subheader("Active model on this session (predicted)")
    show_table(*(ml.predict_lap_times(p) if task == "lap_time" else ml.anomaly_flags(p)))


def compare_ml() -> None:
    c = data.cfg()
    domain = st.radio("Domain", ["fsae", "synthetic", "fastf1"], horizontal=True, key="cmp_ml_dom")
    rows = data.sessions(domain)
    if not rows:
        st.info(f"No stored {domain} sessions.")
        return
    names = session_names(rows)
    task = st.radio("Task", list(c["ml"]["tasks"]), horizontal=True, key="cmp_ml_task")
    sel = st.multiselect("Sessions", list(names), default=list(names), format_func=names.get,
                         key=f"cmp_ml_sel_{domain}")
    if st.button("Run comparison", key="cmp_ml_run"):
        try:
            st.session_state.cmp_ml = ml.compare_models(task, sel)
        except ValueError as e:
            st.session_state.cmp_ml = None
            st.warning(str(e))
    if got := st.session_state.get("cmp_ml"):
        st.caption(f"Same task, data and split: {got[1]['n_train']} train / {got[1]['n_test']} test "
                   f"laps. Models are trained temporarily and not stored.")
        st.dataframe(got[0], hide_index=True)


def export_view(p: data.Prepared) -> None:
    ins = ml.all_insights(p)
    st.caption("Insights and alerts are for the selected session; ML files cover all runs.")
    for col, (label, name, blob) in zip(st.columns(4), [
            ("ML metrics", "ml_metrics.csv", analysis.export_ml_metrics()),
            ("Performance history", "ml_history.csv", analysis.export_history()),
            ("Insights", f"{p.sid}_insights.csv", analysis.export_insights(p.sid, ins)),
            ("Alerts (red/yellow)", f"{p.sid}_alerts.csv", analysis.export_alerts(p.sid, ins))]):
        col.download_button(label, blob, file_name=name, mime="text/csv", width="stretch",
                            key=f"dl_{name}")


def live_panel() -> None:
    hw = data.cfg()["hardware"]
    st.subheader("Live telemetry")
    a, b, c, d = st.columns([3, 1, 1, 1])
    host = a.text_input("Broker host", hw["broker"]["host"], key="live_host")
    port = int(b.number_input("Port", 1, 65535, hw["broker"]["port"], key="live_port"))
    if c.button("Connect", key="live_connect"):
        try:
            rx = hardware.Receiver(hw["broker"]["topic_prefix"])
            rx.connect(host, port)
            st.session_state.rx = rx
        except RuntimeError as e:
            st.error(str(e))
    if d.button("Disconnect", key="live_disconnect") and st.session_state.get("rx"):
        st.session_state.rx.disconnect()
    live_fragment()


@st.fragment(run_every=1)
def live_fragment() -> None:
    rx = st.session_state.get("rx")
    if rx is None:
        st.info("Not connected. Recording on the Pi continues regardless of this connection.")
        return
    n = rx.counts()
    for col, (k, v) in zip(st.columns(5), [("Connection", "connected" if n["connected"] else "disconnected"),
                                           ("Device", n["device"]), ("Samples", n["received"]),
                                           ("Duplicates", n["duplicates"]), ("Missing", n["missing"])]):
        col.metric(k, v)
    age = rx.age()
    st.caption(f"Last sample {age:.1f} s ago" if age is not None else "No samples yet.")
    df = rx.frame().tail(300)
    if df.empty:
        return
    chans = [x for x in df.columns if x not in hardware.META]
    pick = st.multiselect("Live channels", chans, default=chans[:1], key="live_ch")
    if pick:
        st.plotly_chart(px.line(df, x="time", y=pick), width="stretch")
    if "fb" not in st.session_state:
        fb = data.cfg()["hardware"]["feedback"]
        st.session_state.fb = hardware.Feedback(fb["backend"], fb["min_interval_s"], fb["pins"])
    last = df.iloc[-1]
    for ch, lim in data.cfg()["limits"].items():  # measured thresholds, not model output
        v = last.get(ch)
        sev = None if pd.isna(v) else "red" if v >= lim["crit"] else "yellow" if v >= lim["warn"] else None
        if sev:
            msg = f"{ch} = {v:.1f} (live, measured)"
            (st.error if sev == "red" else st.warning)(msg)
            st.session_state.fb.alert(sev, msg)
    st.caption("Live alerts are measured limit checks. Model alerts run on completed laps "
               "after the session, only when the model's validated F1 allows it.")


def hybrid_panel(p: data.Prepared) -> None:
    st.subheader("Reference and reconciliation")
    lt, note = analysis.lap_table(p)
    cols = [x for x in p.df.columns if x not in ("time", "lap") and pd.api.types.is_numeric_dtype(p.df[x])]
    if lt is not None and cols:
        ch = st.selectbox("Reference channel", cols, index=cols.index("speed") if "speed" in cols else 0,
                          key=f"hyb_ch_{p.sid}")
        lap = int(lt.loc[lt["lap_time_s"].idxmin(), "lap"])
        g = p.df[p.df["lap"] == lap]
        st.plotly_chart(px.line(x=g["time"] - g["time"].iloc[0], y=g[ch], labels={"x": "s from lap start", "y": ch}),
                        width="stretch")
        st.caption(f"Reference: best lap ({lap}) of the selected session (derived).")
    else:
        st.info(note if lt is None else "no numeric channels")
    up = st.file_uploader("Pi recording CSV", type="csv", key="hyb_up")
    if up:
        rx = st.session_state.get("rx")
        streamed = rx.frame() if rx else pd.DataFrame()
        merged, stats = hardware.reconcile(streamed, pd.read_csv(up))
        st.dataframe(pd.DataFrame([stats]), hide_index=True)
        st.download_button("Merged CSV", merged.to_csv(index=False).encode(), "merged.csv",
                           "text/csv", key="hyb_dl")


def session_names(rows: list[dict]) -> dict[str, str]:
    return {r["id"]: " ".join(x for x in (r["vehicle"], r["name"], r["stype"], r["driver"],
                                          r["run"]) if x) or r["id"] for r in rows}


def compare_f1_fsae() -> None:
    f1, fs = data.sessions("fastf1"), data.sessions("fsae")
    if not f1 or not fs:
        st.info("Needs at least one stored FastF1 session and one FSAE session.")
        return
    n1, n2 = session_names(f1), session_names(fs)
    a = st.selectbox("FastF1 session", list(n1), format_func=n1.get, key="cmp_f1")
    b = st.selectbox("FSAE session", list(n2), format_func=n2.get, key="cmp_fs")
    df, note = analysis.f1_vs_fsae(data.prepare(a), data.prepare(b))
    st.warning(note)
    if df is not None:
        st.dataframe(df, hide_index=True)


def compare_fsae() -> None:
    rows = data.sessions("fsae")
    if st.checkbox("Include synthetic test data", key="inc_synth"):
        rows = rows + data.sessions("synthetic")
    if not rows:
        st.info("Import FSAE sessions first.")
        return
    names = session_names(rows)
    by = st.radio("Group by", list(analysis.GROUP_FIELDS), format_func=analysis.GROUP_FIELDS.get,
                  horizontal=True, key="cmp_by")
    sel = st.multiselect("Sessions", list(names), default=list(names), format_func=names.get,
                         key="cmp_sel")
    df, note = analysis.group_comparison([data.prepare(i) for i in sel], by)
    show_table(df, note)


COMPARES = {"F1 vs FSAE": compare_f1_fsae, "ML model comparison": compare_ml,
            "FSAE comparison": compare_fsae}


def ref_view(p: data.Prepared) -> None:
    """Lap A vs lap B (same domain; any stored session): distance delta + speed overlay."""
    rows = data.sessions(p.session["domain"])
    names = session_names(rows)
    ids = list(names)
    bid = st.selectbox("Session B", ids, index=ids.index(p.sid), format_func=names.get,
                       key=f"rs_{p.sid}")
    pb = p if bid == p.sid else data.prepare(bid)
    la, lb = _laps(p), _laps(pb)
    if not la or not lb:
        st.warning("needs laps in both sessions")
        return
    a = st.selectbox("Lap A (reference)", la, key=f"ra_{p.sid}")
    b = st.selectbox("Lap B", lb, index=min(1, len(lb) - 1) if bid == p.sid else 0,
                     key=f"rb_{p.sid}")
    df, note = analysis.reference_delta(p, a, pb, b)
    if df is not None:
        st.plotly_chart(px.line(df, x="distance_m", y="delta_s"), width="stretch")
        if "speed" in p.df and "speed" in pb.df:
            sp = pd.concat([
                pd.DataFrame({"distance_m": g["distance"] - g["distance"].iloc[0],
                              "speed": g["speed"], "lap": f"{tag}: {names[q.sid]} lap {lap}"})
                for tag, q, lap in (("A", p, a), ("B", pb, b))
                for g in [q.df[q.df["lap"] == lap]]])
            st.plotly_chart(px.line(sp, x="distance_m", y="speed", color="lap"),
                            width="stretch")
    show_table(df, note)


def pace_view(p: data.Prepared) -> None:
    laps = data.f1_laps(p.sid)
    if laps is None:
        st.warning("no official lap file for this session")
        return
    if st.checkbox("Accurate laps only", True, key=f"pace_acc_{p.sid}"):
        laps = laps[laps["accurate"].eq(True)]
    st.caption("official timing (measured)")
    st.dataframe(laps, hide_index=True)
    st.plotly_chart(px.scatter(laps, x="lap", y="lap_time_s", color="compound"),
                    width="stretch")


def render_view(name: str, p: data.Prepared) -> None:
    st.subheader(name)
    if name in TABLES:
        df, note = TABLES[name](p)
        show_table(df, note, index=name == "Correlation")
        if name == "Sectors" and df is not None:
            ideal, n = analysis.ideal_lap(df)
            st.write(f"Best actual {ideal['best_actual_s']:.3f} s · ideal "
                     f"{ideal['ideal_s']:.3f} s ({n})")
    elif name == "Insights":
        ins = ml.all_insights(p)
        st.dataframe(pd.DataFrame(ins), hide_index=True) if ins else st.write("No insights.")
    else:
        {"Data": data_view, "Plots": plots_view, "Reference lap": ref_view,
         "Pace": pace_view, "ML": ml_view,
         "Export": export_view}[name](p)


def dashboard(c: dict) -> None:
    module, mode = st.session_state.module, st.session_state.mode
    with st.sidebar:
        st.button("Back to mode", on_click=go, args=("mode",))
        st.button("Back to launcher", on_click=go, args=("launcher",))
        if module == "FSAE":
            st.button("Vehicle Configuration", disabled=True)
    st.title(f"{module} · {mode}")

    if mode != "Offline" and module != "FSAE":
        st.info("Live and Hybrid apply to FSAE only.")
    prep = session_panel(DOMAIN[module]) if module in DOMAIN else None
    if module == "FSAE" and mode != "Offline":
        live_panel()
        if mode == "Hybrid" and prep:
            hybrid_panel(prep)
    n = analysis.counts(ml.all_insights(prep) if prep else [])
    for col, sev in zip(st.columns(len(SEVERITIES)), SEVERITIES):
        col.metric(sev.capitalize(), n[sev])

    st.subheader("Data source")
    if prep:
        s, rate = prep.session, prep.session["sample_rate"]
        st.write(f"{s['domain']} · {s['rows']} rows · "
                 f"{f'{rate:.1f} Hz' if rate else 'rate unknown'} · "
                 f"{prep.laps} laps ({prep.lap_method})")
        if prep.derived:
            st.caption("Derived channels: " + ", ".join(prep.derived))
    else:
        st.write("No session loaded.")
    with st.expander("Data quality", expanded=any(i["level"] == "red" for i in prep.issues)
                     if prep else False):
        if prep and prep.issues:
            st.dataframe(pd.DataFrame(prep.issues), hide_index=True)
        else:
            st.write("No issues." if prep else "No data loaded.")

    names = (COMPARISONS if module == "COMPARISON LAB"
             else ["Pace"] + VIEWS if module == "FASTF1" else VIEWS)
    live = COMPARE_LIVE if module == "COMPARISON LAB" else LIVE_VIEWS if prep else set()
    for i, name in enumerate(names):
        with st.columns(4)[i % 4]:
            st.button(name, key=f"view_{name}", disabled=name not in live,
                      width="stretch", on_click=st.session_state.update,
                      kwargs={"view": name})
    st.caption("Greyed views are not built yet.")
    view = st.session_state.get("view")
    if view in live:
        if module == "COMPARISON LAB":
            st.subheader(view)
            COMPARES[view]()
        else:
            render_view(view, prep)


def main() -> None:
    st.set_page_config(page_title="Telemetry", layout="wide")
    st.session_state.setdefault("screen", "launcher")
    c = data.cfg()
    {"launcher": launcher, "mode": mode_screen, "dashboard": dashboard}[
        st.session_state.screen](c)


main()
