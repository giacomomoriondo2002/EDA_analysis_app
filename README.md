# EDA Analysis App

A web-based tool for loading, filtering, and decomposing Electrodermal Activity (EDA) signals. Built with Python and Dash, it provides an interactive interface for processing physiological data recorded with Biopac or exported to plain text formats.

## Features

- Load EDA signals from `.acq` (Biopac), `.txt`, and `.csv` files
- Low-pass Bessel filter with automatic cutoff frequency optimization or manual input
- Signal resampling via `scipy.signal.resample_poly`
- Tonic/phasic driver decomposition using a deconvolution approach based on the EDA impulse response (difference-of-exponentials Green function)
- Interactive Plotly charts with overlayable traces: raw trace, filtered trace, driver, tonic driver, phasic driver, interpolation grid, and peak/mask annotations
- Marker support: automatic extraction from `.acq` files, custom marker lists, or both combined
- Export results to `.txt` with optional log notes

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
python app_alpha_2.5.py
```

Open your browser at `http://127.0.0.1:8050`.

**Workflow:**
1. Enter a folder path and click **surf** to list compatible files.
2. Select a file. For `.acq` files, choose the channel; for `.txt`/`.csv`, set skiprows and column order.
3. Click **open** to load the trace.
4. Optionally filter or resample the trace using the controls that appear.
5. Enter the tau long and tau short parameters and click **analyse trace** to run driver decomposition.
6. Toggle visibility of traces and drivers via the checklist.
7. Click **save files** to export results.

## Project Structure

```
EDA_analysis_app/
├── EDA_analysis_module.py   # Signal processing library (no UI dependency)
├── app_alpha_2.5.py         # Dash web application (current version)
├── assets/                  # CSS files auto-served by Dash
├── requirements.txt
└── CLAUDE.md
```

### `EDA_analysis_module.py`

Pure Python/NumPy/SciPy library. Key components:

| Function | Description |
|---|---|
| `initializer()` | Loads a file, builds the time vector, extracts markers, applies optional Bessel filter |
| `Green_EDA(t, taul, tauv)` | EDA impulse response function (difference of two exponentials) |
| `convolution()` | FFT convolution with physical-unit scaling and multiple output modes |
| `optimize_filter()` | Grid-search for the best Bessel cutoff frequency based on a signal quality index |
| `Good_filter_index()` | Computes a scalar quality score for a given filtered trace |

The `initializer()` return dict:

```python
{
    't':           np.ndarray,   # time vector
    'trace':       np.ndarray,   # filtered or raw signal
    'markers':     np.ndarray,   # event marker times
    'fs':          float,        # sampling frequency
    'filter_info': ...           # (cutoff_freq, index) or index
}
```

### `app_alpha_2.5.py`

Dash application. All mutable state is stored in `dcc.Store` components and passed between callbacks:

| Store | Contents |
|---|---|
| `trace_settings` | File loading parameters (filetype, channel, filter options, resample options) |
| `driver_settings` | Decomposition parameters (tau, delta, interpolation grid, deconvolution settings) |
| `saving_settings` | Export options (columns to save, filename, log note) |
| `present_traces` | Currently loaded and processed trace arrays |
| `present_drivers` | Computed driver, tonic driver, phasic driver arrays |
| `present_grid_masks` | Peak and mask arrays used for visualization |

## License

To be defined.
