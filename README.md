# EDA Analysis App

A web-based tool for loading, filtering, resampling, selecting regions of interest, and decomposing Electrodermal Activity (EDA) signals. Built with Python and Dash, it provides an interactive interface for processing physiological data recorded with Biopac or exported to plain text formats.

## Features

- Load EDA signals from `.acq` (Biopac), `.txt`, and `.csv` files
- Low-pass Bessel filter with automatic cutoff frequency optimization or manual input
- Signal resampling via `scipy.signal.resample_poly`
- Tonic/phasic driver decomposition using a deconvolution approach based on the EDA impulse response (difference-of-exponentials Green function)
- Reconstruction of tonic and phasic EDA traces from tonic/phasic drivers
- Unified Plotly figure with synchronized EDA and driver subplots
- ROI selection directly from the graph with apply/reset controls
- Marker support for loaded traces
- Export results to `.txt` with optional log notes

## Recent Notes

- ROI-aware resampling rebuild: when an ROI is already active and resampling is enabled or updated, the rebuilt `resampled trace` is now cropped again to the active ROI bounds so no resampled tail is shown outside the selected interval.

## Requirements

- Python 3.x
- Dependencies listed in `requirements.txt`

## Installation

```bash
git clone <repo-url>
cd EDA_analysis_app
python -m venv EDA_venv
# Windows:
source EDA_venv/Scripts/activate
# macOS/Linux:
source EDA_venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python app_alpha_2.6.py
```

Open your browser at `http://127.0.0.1:8050`.

## Workflow

1. Enter a folder path and click **surf** to list compatible files.
2. Select a file. For `.acq` files, choose the channel; for `.txt`/`.csv`, set `skiprows` and column order.
3. Click **open** to load the trace.
4. Optionally filter or resample the trace using the controls that appear.
5. Enter `tau long` and `tau short`, then click **analyse trace** to run driver decomposition.
6. Toggle visible traces, drivers, peaks, masks, and reconstructed tonic/phasic traces from the checklists.
7. Use graph zoom to define a ROI, then apply or reset it.
8. Click **save files** to export the selected datasets.

## Project Structure

```text
EDA_analysis_app/
|-- EDA_analysis_module.py   # Signal processing library (no UI dependency)
|-- app_alpha_2.6.py         # Dash web application (current working version)
|-- app_alpha_2.5.py         # Previous stable snapshot kept as backup/reference
|-- app_alpha_2.py           # Earlier iteration
|-- app_alpha_1.py           # Earliest retained iteration
|-- assets/                  # CSS files auto-served by Dash
|-- requirements.txt
|-- README.md
`-- CLAUDE.md
```

### `EDA_analysis_module.py`

Pure Python/NumPy/SciPy library. Key components:

| Function | Description |
|---|---|
| `initializer()` | Loads a file, builds the time vector, extracts markers, applies optional Bessel filter |
| `Green_EDA(t, taul, tauv)` | EDA impulse response function (difference of two exponentials) |
| `convolution()` | FFT convolution with physical-unit scaling and multiple output modes |
| `patcher()` | Builds a uniformly sampled patched trace/time pair for later analysis |
| `optimize_filter()` | Grid-search for the best Bessel cutoff frequency based on a signal quality index |
| `visualizer()` | Produces the driver, tonic/phasic components, peaks, masks, and interpolation grid used by the UI |
| `txt_file_writer()` | Saves selected arrays to a text file |

The `initializer()` return dict:

```python
{
    "t": np.ndarray,
    "trace": np.ndarray,
    "markers": np.ndarray,
    "fs": float,
    "filter_info": ...
}
```

### `app_alpha_2.6.py`

Dash application. All mutable state is stored in `dcc.Store` components and passed between callbacks:

| Store | Contents |
|---|---|
| `trace_settings` | File loading parameters, filter settings, and resample settings |
| `driver_settings` | Decomposition parameters, patching settings, and driver filtering options |
| `saving_settings` | Export options (columns to save, filename, log note) |
| `present_traces` | Loaded trace, filtered trace, patched trace, resampled trace, markers, and active trace/time vectors |
| `present_drivers` | Driver, filtered driver, tonic/phasic drivers, patched driver, and reconstructed tonic/phasic traces |
| `present_grid_masks` | Peak and mask arrays used for visualization |
| `trace_vis_choice` | Which EDA-domain traces are currently visible |
| `driver_vis_choice` | Which driver-domain elements are currently visible |
| `roi_store` | Current selected ROI bounds (`t0`, `tf`) |

Main callback pipeline:

1. `save_params()` updates state from UI controls.
2. `trace_extractor()` loads and preprocesses the trace.
3. `driver_extractor()` computes drivers, masks, and reconstructed components.
4. `combined_figure()` builds the unified two-row Plotly figure.
5. `roi_updater()` manages ROI selection from graph relayout events.
6. `data_saver()` exports selected datasets to disk.

Implementation note:
- `_build_present_traces()` performs a final ROI crop on rebuilt resampled vectors so the `trace_settings` rebuild path behaves consistently with the in-memory ROI apply path.

## License

To be defined.
