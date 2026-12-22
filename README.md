# Smol Telemetry

Lightweight telemetry analysis for Formula Student and Formula 1. Import a CSV, inspect the signals, compare laps, and explore braking, cornering, thermal, vibration, and data quality insights in one local dashboard.

<p align="center">
  <img src="assets/dashboard-preview.svg" alt="Smol Telemetry dashboard preview" width="900">
</p>

## What it does

- **FSAE telemetry:** import CSV logs, map channels, inspect data quality, and compare runs.
- **F1 data:** browse free historical sessions from 2023 onward through OpenF1. No F1 TV subscription is needed for historical data. Live OpenF1 data is outside the free tier.
- **Lap analysis:** lap and sector tables, reference-lap deltas, speed plots, braking and cornering events.
- **Signals and insights:** thermal and vibration views, correlations, measured limit checks, and optional ML analysis.
- **Live and hybrid modes:** MQTT telemetry, CSV replay, recording, and reconciliation tools for FSAE workflows.
- **Local-first storage:** imported telemetry and derived views are stored on the machine running the app.

## Quick start

Requires Python 3.10 or newer.

```bash
python -m venv .venv
```

Activate the environment, then install dependencies and start the dashboard:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open `http://localhost:8501`.

On Windows PowerShell, activate with:

```powershell
.\.venv\Scripts\Activate.ps1
```

## F1 historical data

Choose **FASTF1**, then use the **Download historical F1 data (OpenF1)** panel. Select a season, event, session, and driver, then download. Historical data is available from 2023 onward through OpenF1. OpenF1 is an independent, unofficial project and applies fair-use request limits.

## CSV imports

Use the FSAE module’s **Import CSV** panel. The channel mapper recognizes common signal names and units. Unix epoch timestamps in milliseconds are converted to elapsed seconds automatically. If a column is not recognized, use the Data view to adjust its mapping.

## Configuration and data

- Edit `config.yaml` for channel aliases, units, limits, environment behavior, and hardware settings.
- Runtime data is written under `data/` by default. Set `TELEMETRY_DATA_DIR` to use another location.
- Runtime databases, recordings, model artifacts, and imported telemetry are intentionally excluded from Git.

## Development

```bash
python -m pytest -q
```

Optional features such as FastF1, MQTT, XGBoost, and the C++ accelerator have separate dependencies noted in `requirements.txt` or the source modules.

## License

See [LICENSE](LICENSE).
