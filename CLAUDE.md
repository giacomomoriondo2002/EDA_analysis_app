# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

**Setup:**
```bash
python -m venv EDA_venv
source EDA_venv/Scripts/activate  # Windows
pip install -r requirements.txt
```

**Run the app:**
```bash
python app_alpha_2.5.py
```
The Dash server starts locally (default: http://127.0.0.1:8050).

**Run tests:**
```bash
pytest
# Single test file:
pytest tests/test_foo.py
# Single test:
pytest tests/test_foo.py::test_name
```

## Architecture

The project has two main components:

### `EDA_analysis_module.py` — Signal processing library
Pure Python/NumPy/SciPy module with no Dash dependency. Key functions:
- `initializer()` — loads `.acq` (Biopac), `.txt`, or `.csv` files; applies optional low-pass Bessel filter; returns a dict with keys `t`, `trace`, `markers`, `fs`, `filter_info`
- Driver decomposition functions — decompose the EDA trace into tonic and phasic components
- Filter optimization — automatic cutoff frequency selection based on signal quality heuristics

### `app_alpha_2.5.py` — Dash web application (active version)
Imports `EDA_analysis_module as EDA`. Architecture:
- Two top-level settings dicts (`trace_settings`, `driver_settings`) act as mutable state passed through Dash callbacks via `dcc.Store` components
- File browser UI lets users pick `.acq`/`.txt`/`.csv` files from a configurable work folder
- Callbacks process the trace and driver pipelines separately; the processed results are stored in `dcc.Store` and consumed by visualization callbacks
- Plotly `go.Figure` objects are built per-callback and displayed via `dcc.Graph`

`app_alpha_1.py` and `app_alpha_2.py` are earlier iterations kept for reference; they are not used.

### `assets/` — CSS
Dash automatically serves all files in `assets/`. Each file scopes styles to a specific component type (buttons, dropdowns, inputs, loading spinner).
