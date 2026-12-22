"""Telemetry box: sources, recorder, MQTT publisher/receiver, reconcile, driver feedback.
Pi-safe: stdlib + PyYAML at import. pandas only in desktop-side functions; paho only when streaming.
CLI: python hardware.py record --session ID --hz 20 --source sim --mqtt HOST --duration N"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import logging
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("telemetry")
META = ("session_id", "seq", "time")


def hw_cfg() -> dict:
    with (ROOT / "config.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)["hardware"]


# ---------- sources ----------
class Source:
    """Sensor interface. read() -> {channel: value|None}, or None when exhausted."""
    channels: list[str] = []

    def read(self) -> dict | None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class SimulatedSource(Source):
    """Elliptical track, 60 s laps, no randomness (reproducible)."""
    channels = ["lat", "lon", "speed", "rpm", "throttle", "brake", "coolant_temp"]

    def __init__(self, hz: float = 20.0, lap_s: float = 60.0):
        self.hz, self.lap_s, self.n = hz, lap_s, 0

    def read(self) -> dict:
        th = 2 * math.pi * (self.n / self.hz) / self.lap_s
        speed = 60 + 20 * math.sin(2 * th)
        self.n += 1
        return {"lat": round(12.0 + 0.001 * math.sin(th), 7),
                "lon": round(77.0 + 0.002 * math.cos(th), 7), "speed": round(speed, 2),
                "rpm": round(3000 + 40 * speed),
                "throttle": round(max(0.0, min(100.0, 50 + 50 * math.sin(2 * th))), 1),
                "brake": int(math.sin(2 * th) < -0.7), "coolant_temp": round(80 + 0.002 * self.n, 2)}


def _num(x: str):
    if x == "":
        return None
    try:
        return float(x)
    except ValueError:
        return x


class CsvReplaySource(Source):
    """Replays a recorded CSV (all columns except session_id/seq/time), then ends."""

    def __init__(self, path: str):
        with open(path, newline="", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.channels = [c for c in (self.rows[0] if self.rows else {}) if c not in META]
        self.i = 0

    def read(self) -> dict | None:
        if self.i >= len(self.rows):
            return None
        r = self.rows[self.i]
        self.i += 1
        return {c: _num(r[c]) for c in self.channels}


def load_source(spec: str, hz: float = 20.0) -> Source:
    """'sim' | 'replay:<file>' | 'module:package.Class' (class takes no arguments)."""
    if spec == "sim":
        return SimulatedSource(hz)
    if spec.startswith("replay:"):
        return CsvReplaySource(spec[len("replay:"):])
    if spec.startswith("module:") and "." in spec:
        mod, _, cls = spec[len("module:"):].rpartition(".")
        return getattr(importlib.import_module(mod), cls)()
    raise ValueError(f"source must be 'sim', 'replay:<file>' or 'module:package.Class', got {spec!r}")


# ---------- recorder ----------
class Recorder:
    """Fixed-rate CSV recorder. Local file is the truth; streaming failures never stop it."""

    def __init__(self, session_id: str, source: Source, hz: float = 20.0, out_dir=None,
                 publisher=None, clock=time.monotonic, sleep=time.sleep):
        self.sid, self.source, self.hz = session_id, source, hz
        self.publisher, self.clock, self.sleep = publisher, clock, sleep
        d = Path(out_dir) if out_dir else ROOT / hw_cfg()["recordings_dir"]
        d.mkdir(parents=True, exist_ok=True)
        self.path = d / f"{session_id}.csv"
        self.header = [*META, *source.channels]
        self.seq, self.offset, self.publish_errors, self._stop = 0, 0.0, 0, False
        if self.path.exists() and self.path.stat().st_size:
            self._resume()

    def _resume(self) -> None:
        raw = self.path.read_bytes()
        if not raw.endswith(b"\n"):  # power cut mid-row: drop the partial line
            self.path.write_bytes(raw[:raw.rfind(b"\n") + 1])
        with self.path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        if not rows or rows[0] != self.header:
            raise ValueError(f"{self.path} has different columns; use another session id")
        ok = [r for r in rows[1:] if len(r) == len(self.header)]
        if ok:
            self.seq, self.offset = int(ok[-1][1]) + 1, float(ok[-1][2]) + 1 / self.hz

    def stop(self) -> None:
        self._stop = True

    def _publish(self, t: float, sample: dict) -> None:
        if self.publisher is None:
            return
        try:
            self.publisher.publish(self.sid, self.seq, t,
                                   {c: sample.get(c) for c in self.source.channels})
        except Exception:  # noqa: BLE001 - streaming must never interrupt recording
            self.publish_errors += 1

    def run(self, duration: float | None = None, max_samples: int | None = None) -> int:
        """Record until stop(), duration, max_samples or source end. Returns samples written."""
        new = not self.path.exists() or not self.path.stat().st_size
        n, t0 = 0, self.clock()
        last_sync = t0
        with self.path.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(self.header)
            try:
                while not self._stop:
                    now = self.clock()
                    if (duration is not None and now - t0 >= duration) or (
                            max_samples is not None and n >= max_samples):
                        break
                    sample = self.source.read()
                    if sample is None:
                        break
                    t = round(self.offset + (now - t0), 3)
                    w.writerow([self.sid, self.seq, t]
                               + ["" if sample.get(c) is None else sample[c] for c in self.source.channels])
                    f.flush()
                    if now - last_sync >= 1.0:  # fsync about once per second
                        os.fsync(f.fileno())
                        last_sync = now
                    self._publish(t, sample)
                    self.seq += 1
                    n += 1
                    wait = t0 + n / self.hz - self.clock()
                    if wait > 0:
                        self.sleep(wait)
            finally:
                f.flush()
                os.fsync(f.fileno())
                self.source.close()
        return n


# ---------- MQTT (optional) ----------
def _paho_client():
    try:
        import paho.mqtt.client as mqtt
    except ImportError as e:
        raise RuntimeError("paho-mqtt not installed: pip install paho-mqtt") from e
    if hasattr(mqtt, "CallbackAPIVersion"):  # paho 2.x
        return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    return mqtt.Client()  # paho 1.x


class Publisher:
    """Non-blocking QoS 0 streaming, auto-reconnect, retained status with last will 'offline'."""

    def __init__(self, host: str, port: int = 1883, prefix: str = "telemetry", client=None):
        self.prefix, self.status_topic = prefix, f"{prefix}/status"
        self.client = client or _paho_client()
        self.client.will_set(self.status_topic, "offline", qos=1, retain=True)
        self.client.reconnect_delay_set(1, 30)
        self.client.max_queued_messages_set(100)  # bounded memory on the Pi while offline
        self.client.on_connect = self._on_connect
        self.client.connect_async(host, port, keepalive=30)
        self.client.loop_start()

    def _on_connect(self, client, userdata, flags, rc, *props) -> None:  # paho 1.x and 2.x
        client.publish(self.status_topic, "online", qos=1, retain=True)

    def publish(self, sid: str, seq: int, t: float, channels: dict) -> None:
        self.client.publish(f"{self.prefix}/{sid}/data", json.dumps(
            {"s": sid, "n": seq, "t": t, "c": channels}, separators=(",", ":")), qos=0)

    def close(self) -> None:
        try:  # a clean disconnect skips the last will, so say it ourselves
            self.client.publish(self.status_topic, "offline", qos=1, retain=True
                                ).wait_for_publish(timeout=1)
        except Exception:  # noqa: BLE001
            pass
        self.client.loop_stop()
        self.client.disconnect()


class Receiver:
    """Desktop side. Thread-safe; ingest(topic, payload) can be called directly in tests."""

    def __init__(self, prefix: str = "telemetry", client=None, clock=time.monotonic):
        self.prefix, self._client, self.clock = prefix, client, clock
        self._lock = threading.Lock()
        self.connected, self.device, self.last_rx = False, "unknown", None
        self.received = self.duplicates = self.bad = 0
        self.rows: list[dict] = []
        self._seen: dict[str, set[int]] = {}

    def ingest(self, topic: str, payload) -> None:
        text = payload.decode("utf-8", "replace") if isinstance(payload, (bytes, bytearray)) else str(payload)
        with self._lock:
            if topic == f"{self.prefix}/status":
                self.device = text.strip()
                return
            try:
                d = json.loads(text)
                sid, n, t, c = str(d["s"]), int(d["n"]), float(d["t"]), dict(d["c"])
            except (ValueError, KeyError, TypeError):
                self.bad += 1
                return
            self.last_rx = self.clock()
            seen = self._seen.setdefault(sid, set())
            if n in seen:
                self.duplicates += 1
                return
            seen.add(n)
            self.received += 1
            self.rows.append({"session_id": sid, "seq": n, "time": t, **c})

    def counts(self) -> dict:
        with self._lock:
            missing = sum(max(s) - min(s) + 1 - len(s) for s in self._seen.values() if s)
            return {"connected": self.connected, "device": self.device, "received": self.received,
                    "duplicates": self.duplicates, "missing": missing, "bad": self.bad}

    def age(self) -> float | None:
        return None if self.last_rx is None else self.clock() - self.last_rx

    def frame(self):
        import pandas as pd
        with self._lock:
            rows = list(self.rows)
        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=list(META))

    def connect(self, host: str, port: int = 1883) -> None:
        self._client = self._client or _paho_client()
        c = self._client

        def on_connect(client, userdata, flags, rc, *props):
            self.connected = True
            client.subscribe(f"{self.prefix}/#")

        c.on_connect = on_connect
        c.on_disconnect = lambda client, userdata, *a: setattr(self, "connected", False)
        c.on_message = lambda client, userdata, msg: self.ingest(msg.topic, msg.payload)
        c.reconnect_delay_set(1, 30)
        c.connect_async(host, port, keepalive=30)
        c.loop_start()

    def disconnect(self) -> None:
        if self._client:
            self._client.loop_stop()
            self._client.disconnect()
        self.connected = False


# ---------- reconcile ----------
def reconcile(streamed, local):
    """Local recording is the truth; merge by (session_id, seq). Returns (merged, stats)."""
    import pandas as pd
    key = ["session_id", "seq"]
    if streamed.empty:
        streamed = pd.DataFrame(columns=key)
    local = local.drop_duplicates(key)
    dup = int(streamed.duplicated(key).sum())
    s = streamed.drop_duplicates(key)
    lk, sk = set(zip(local["session_id"], local["seq"])), set(zip(s["session_id"], s["seq"]))
    only = s[[k not in lk for k in zip(s["session_id"], s["seq"])]]
    merged = pd.concat([local.assign(source="local"), only.assign(source="stream")],
                       ignore_index=True).sort_values(key, ignore_index=True)
    return merged, {"local_rows": len(local), "streamed_rows": len(streamed),
                    "duplicates_dropped": dup, "recovered_from_local": len(lk - sk),
                    "only_in_stream": len(only)}


# ---------- driver feedback ----------
class Feedback:
    """Red/yellow only, rate-limited per severity. Backends: none | log | gpio (gpiozero)."""

    def __init__(self, backend: str = "none", min_interval_s: float = 5.0, pins: dict | None = None,
                 clock=time.monotonic):
        if backend not in ("none", "log", "gpio"):
            raise ValueError(f"feedback backend must be none, log or gpio, got {backend!r}")
        self.backend, self.min_interval, self.pins = backend, min_interval_s, pins or {}
        self.clock, self._last, self._dev = clock, {}, None

    def alert(self, severity: str, message: str) -> bool:
        """True if an output was triggered."""
        if severity not in ("red", "yellow") or self.backend == "none":
            return False
        now = self.clock()
        if severity in self._last and now - self._last[severity] < self.min_interval:
            return False
        self._last[severity] = now
        if self.backend == "log":
            log.warning("[%s] %s", severity, message)
        else:
            self._gpio(severity)
        return True

    def _gpio(self, severity: str) -> None:
        if self._dev is None:
            from gpiozero import LED, Buzzer  # lazy: only on the Pi
            self._dev = {"red": LED(self.pins["red"]), "yellow": LED(self.pins["yellow"]),
                         "buzzer": Buzzer(self.pins["buzzer"])}
        if severity == "red":
            self._dev["red"].blink(on_time=0.3, off_time=0.3, n=3, background=True)
            self._dev["buzzer"].beep(on_time=0.2, off_time=0.2, n=3, background=True)
        else:
            self._dev["yellow"].blink(on_time=0.5, off_time=0.5, n=2, background=True)


# ---------- CLI ----------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hardware.py")
    r = ap.add_subparsers(dest="cmd", required=True).add_parser("record")
    r.add_argument("--session", required=True)
    r.add_argument("--hz", type=float)
    r.add_argument("--source", default="sim")
    r.add_argument("--mqtt", metavar="HOST")
    r.add_argument("--duration", type=float)
    r.add_argument("--out")
    a = ap.parse_args(argv)
    cfg = hw_cfg()
    hz = a.hz or cfg["hz"]
    pub = None
    if a.mqtt:
        try:
            pub = Publisher(a.mqtt, cfg["broker"]["port"], cfg["broker"]["topic_prefix"])
        except RuntimeError as e:  # recording continues locally
            print(f"streaming disabled: {e}", file=sys.stderr)
    rec = Recorder(a.session, load_source(a.source, hz), hz, a.out, pub)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: rec.stop())
    n = rec.run(duration=a.duration)
    if pub:
        pub.close()
    print(f"recorded {n} samples to {rec.path} ({rec.publish_errors} publish errors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
