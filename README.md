# bb_metrics

A Python package for processing and analyzing honey bee behavioral data from BeesBook tracking experiments. This package handles trajectory processing, behavioral metrics calculation, and feeder/exit camera data analysis.

## Overview

`bb_metrics` provides a complete pipeline for transforming raw tracking data into analyzable behavioral metrics for honey bee colonies. It processes:

- **Trajectory data** from overhead observation hive cameras (tracked bee positions over time)
- **Feeder/exit camera detections** (bee visits to feeding stations and hive exits)
- **Behavioral metrics** computed at various time scales (1min, 5min, hourly, daily)

The package supports multi-hive experiments with configurable experimental setups and treatment schedules.

**Metric definitions:** see [METRICS.md](METRICS.md) for what every metric column means, its
units, thresholds and code location.

## Installation

```bash
# Clone the repository
git clone https://github.com/BioroboticsLab/bb_metrics.git
cd bb_metrics

# Install (recommended: use a virtual environment). Dependencies come from pyproject.toml.
pip install -e .
```

## Mosaic

The subpackage `bb_metrics.mosaic` (source folder `mosaic_adapter/`) computes the
five-minute per-bee measurements inside a [mosaic](https://github.com/EcodylicScience/mosaic)
dataset. It converts staged hive-hour trajectory files into mosaic tracks, runs the
BB Metrics code of this package on them, and records the package's fingerprint. A feature
step refuses to compute with other metric code than the code its recipe names. The
conversion step is named by the converter's version, which changes when converted rows do.

```bash
# from a clone of this repository, in the environment that is to run it
pip install -e ".[mosaic]"

# without a clone
pip install "bb_metrics[mosaic] @ git+https://github.com/BioroboticsLab/bb_metrics"
```

The extra needs Python 3.13 or later. On an earlier Python the extra does not install
mosaic, and `import bb_metrics.mosaic` raises an `ImportError` that names the extra. The
plain `pip install -e .` is unchanged. A recipe that sets `series: "recording"` needs
mosaic `main` until its next release.

**License.** bb_metrics is MIT. The extra installs mosaic, which is
AGPL-3.0-or-later. Using the two together puts the combination under the AGPL.

### Workflow

Three commands take a window of a season to the product. Every path below is a
placeholder.

```bash
python -m bb_metrics.mosaic.stage \
    --share /path/to/season_share --out /path/to/stage \
    --start 2030-01-01T00:00:00Z --end 2030-01-08T00:00:00Z \
    --config-name season2030.py --tag-log tag_log_season2030.csv

python -m bb_metrics.mosaic.build \
    --stage /path/to/stage --work /path/to/work --origin 2030-01-01T00:00:00Z

python -m mosaic pipeline run -m /path/to/work/dataset/dataset.yaml \
    --recipe @/path/to/work/recipes/five_minute.json --workers 4 --parallel-mode process
```

- `stage` copies the window's camera files and the hive's all-detections files (they feed
  the density columns), the season config, the calibration, the tag tables and the comb
  grids from the share into a read-only stage with a checksum manifest. It lists a
  camera or all-detections file that the share lacks in `SOURCE-MISSING`. It stops
  before a copy that would leave less than `--min-free-gb` (default 30) free.
- `build` makes `work/dataset`, defines the `bbmetrics-five-minute` feature in it, and
  writes `work/recipes/five_minute.json` and `work/provenance.json`. It does not run a step. The
  recipe has three steps: `convert`, `bbmetrics` (with the all-detections density
  columns) and `bbmetrics_nodensity`.
- `mosaic pipeline run` computes the steps.

Parameters a user sets:

- `--origin` (required for `build`): the UTC instant where the recording axis starts.
  The `time` of every row is seconds since it. The package does not default it. A
  wrong origin gives wrong times without an error.
- `--hive` (`stage` and `build`, default `A`): the hive to stage and compute.
- `--min-num-detections` (`build`): the detection gate of a bin. Without it, the gate
  derives from each file's frame rate, as in a direct BB Metrics run. The feature's
  `period` (default `5min`) and `min_track_seconds` (default 5) are params of the
  recipe's feature steps.

### MCP connector

`mosaic agent serve --config <yaml>` serves a dataset to an MCP client. It needs
`pip install "mosaic-behavior[mcp]"` in the environment of `bb_metrics[mosaic]`. The
feature is a `def:` definition. The server must allow feature definitions. A
template for the configuration file, whose relative paths are read from the file's
folder:

```yaml
datasets:
  - /path/to/work/dataset
recipe_roots:
  - /path/to/work/recipes
allow_feature_definitions: true
max_workers: 4
allow_process_mode: true
```

An MCP client entry (the `.mcp.json` of Claude Code) that starts the server on a remote
host over SSH:

```json
{
  "mcpServers": {
    "bb-metrics": {
      "command": "ssh",
      "args": [
        "-T", "<host>",
        "cd <dir> && exec <env>/bin/python -m mosaic agent serve --config <yaml>"
      ]
    }
  }
}
```

The server must run in the environment where `bb_metrics[mosaic]` is installed. The
converter `bb_metrics__hive_hour` and the feature's package code load from that
environment, and a server in another environment cannot convert or compute.

## Configuration

Experiment configs are **not** stored in this repo (they hold experiment-specific
paths and settings). Each experiment's config is a plain Python module kept in that
experiment's data folder, and loaded by **path**:

```python
import bb_metrics
cfg = bb_metrics.load_config("/path/to/your/beesbook2025/berlin2025.py")
bb_metrics.set_config(cfg)
```

Use [`config/example_config.py`](config/example_config.py) as a template: copy it into
your experiment's data folder, rename it (e.g. `berlin2025.py`), and fill in the paths,
dates, hive/camera topology, and imaging constants. The shared `label_classes.json`
ships with the package and is resolved automatically via `default_label_config_path()`.


## Processing Pipeline

The data processing workflow consists of three main steps:

### Step 0: Calibration and Setup

**Notebook**: `0 - Get corner points and px-cm.ipynb`

- Load comb background images
- Annotate frame corners and calibration distances
- Calculate pixel-to-cm conversion factors
- Verify camera rotation settings

**Notebook**: `0 - Save tag info and feeder use data.ipynb`

- Load bee tag assignment data
- Prepare treatment schedules
- Set up metadata for the experiment

### Step 1: Comb Annotations (Optional)

**Notebook**: `1 - Comb images and annotations.ipynb`

Creates spatially-resolved comb substrate maps from external annotation tool output:

```python
from bb_metrics import datafunctions as dfunc

# Load annotation images from specialized comb annotation tool
# Each annotation image has color-coded regions for substrate types
annot_img = load_annotation_image(annot_path)

# Convert to label grids mapping pixel coordinates to substrate labels
label_grid = dfunc.annotation_image_to_grid(annot_img, label_colors)

# Save grids as .npz files for later lookup
np.savez(grid_path, label_grid=label_grid, ds=downsample_factor,
         raw_w=width, raw_h=height, label_order=label_order)
```

**What it does:**
- Loads annotation images from a specialized comb substrate annotation tool (separate from CVAT)
- Creates downsampled grids mapping pixel coordinates to substrate labels
- Supports labels: `empty_cell`, `open_brood`, `capped_brood`, `capped_honey`, `other`
- Enables per-detection substrate classification in metrics calculation

**Outputs**: `grid_<cam>_<timestamp>.npz` files per camera per annotation timepoint

### Step 1: Process Trajectories

**Notebook**: `1 - Process trajectories.ipynb`

Converts raw tracking data (`.dill` files) into cleaned trajectory parquet files:

```python
from bb_metrics import trajectories as traj

# Process trajectory files
pairs, unmatched = traj.process_directory(
    cfg.trackdir,
    cfg.traj_outdir,
    cam_hive_map=cfg.cam_hive_map,
    reprocess=False,
    num_processes=6
)
```

**What it does:**
- Loads raw track files from tracking pipeline
- Filters speed jumps and implausible movements
- Applies camera rotation corrections
- Converts coordinates to hive-centric system
- Saves cleaned trajectories as parquet files (one per camera per video)

**Outputs**: `trajectory_data/{hive}_{camL}_{camR}_{start}_{end}.parquet`

### Step 1b: Process Feeder/Exit Camera Data

**Notebook**: `1 - Feeder cams data.ipynb`

Processes detection data from feeder and exit cameras:

```python
from bb_metrics import feedercams as fc

# Process daily detection files
fc.process_datedir(
    input_dir=cfg.feedercam_input_dir,
    output_dir=cfg.feedercam_daily_dir,
    date_start=cfg.startday,
    date_end=cfg.endday
)

# Calculate average counts per video
fc.process_daily_files(
    daily_dir=cfg.feedercam_daily_dir,
    output_dir=cfg.feedercam_avg_dir,
    date_start=cfg.startday,
    date_end=cfg.endday
)
```

**What it does:**
- Aggregates per-video detections into daily files
- Computes average counts (total, tagged, untagged) per 30-second video
- Handles both CLAHE and non-CLAHE processed detections
- Converts bee IDs to standard format

**Outputs**:
- Daily files: `YYYYMMDD_feedercam-c.parquet`, `YYYYMMDD_feedercam-nc.parquet`
- Average counts: `avgcounts/YYYYMMDD_feedercam-c.parquet`

### Step 2: Calculate Metrics

**Notebook**: `2 - Calculate metrics.ipynb`

Computes behavioral metrics from trajectory data:

```python
from bb_metrics import metrics_pipeline as mp

# Build camera pairs from trajectory files
pairs, unmatched = mp.build_pairs_from_traj(
    traj_files,
    cfg.cam_hive_map
)

# Calculate metrics at 1-minute resolution
mp.run_metrics_from_pairs(
    pairs,
    time_division="1min",
    min_num_detections=12,
    save_xy_hist=True,
    metrics_dir=cfg.metrics_dir,
    num_processes=6,
    grid_lookup=grid_lookup,
    comb_label_order=comb_label_order
)
```

**Metrics computed** (per bee, per time segment):
- **Movement**: dispersion, speed (median, IQR), number of trips
- **Spatial**: fraction of squares visited, distance to exit, distance to top feeder
- **Comb usage**: histogram of positions across 4 frames, frame center positions
- **Activity**: in-place events, burst events, large turn events
- **Social**: number of nearby bees (0-2 bee-distances)
- **Comb state**: empty cells, open brood, capped brood, capped honey, other cells

**Outputs**:
- `metrics-1min-{start}-{end}.parquet` (one row per bee per 1-min segment)
- `metrics-5min-{start}-{end}.parquet` (5-min aggregation)
- Can also generate hourly (`60min`) aggregations

**On a cluster.** The same per-pair work can run as a batch job, one worker per shard of
hive-hour pairs (`python -m bb_metrics.run_metrics`). The Kubernetes submission lives in bb_hpc
(`running_k8s/metrics_submit.py`):

```python
run = mp.submit_metrics_cluster(cfg_path, "1min", bb_hpc_dir="/path/to/bb_hpc", grid_parquet=None)
df_check = mp.check_metrics_complete(pairs, "1min", cfg.metrics_dir)  # ok / empty / error / missing
```

- Only pending pairs are submitted: missing outputs, or outputs older than their trajectories.
  Re-running resubmits only the rest.
- Each run writes `metrics_dir/_cluster/<td>-<stamp>/`:
  - `RUN.json` holds all parameters, and the workers read it;
  - `pairs.jsonl` lists the pairs;
  - `status/*.jsonl` has one line per pair.
- `prepare_metrics_run` writes the run directory without submitting.

### Step 2b: Calculate Visit Metrics

**Notebook**: `2 - Calculate metrics.ipynb` (continuation)

Computes feeder and exit visit statistics:

```python
# Calculate feeder visits
df_feedervisits = mp.calculate_feeder_visits(
    df_feedercam,
    min_interval_seconds=1,
    max_interval_seconds=300
)

# Calculate exit visits
df_exitvisits = mp.calculate_exit_visits(
    df_exitcam,
    min_interval_seconds=1,
    max_interval_seconds=300
)
```

**What it does:**
- Groups consecutive detections into visit events
- Computes visit duration, detection count per visit
- Links visits to individual bees (for tagged detections)

**Outputs**:
- `df_feedervisits.parquet` (bee_id, cam_id, start_time, end_time, duration_seconds, detection_count)
- `df_exitvisits.parquet`

### Step 3: Analysis and Visualization

**Notebooks**:
- `3 - Metrics analysis - v1.ipynb` - Behavioral metrics analysis
- `3 - Feederplots.ipynb` - Feeder/exit camera visualizations

Load and analyze processed metrics:

```python
# Load metrics
df_metrics = pd.read_parquet(cfg.metrics_dir / 'metrics-5min-*.parquet')
df_feedervisits = pd.read_parquet(cfg.metrics_dir / 'df_feedervisits.parquet')

# Add treatment information
# ... (see notebooks for treatment processing)

# Plot metrics by hour of day, treatment status, etc.
# Use displayfunctions (bp) for standardized plots
```

**Common analyses:**
- Hour-of-day activity patterns
- Treatment vs. control comparisons
- Metrics aligned to feeder visits
- Daily and hourly aggregations
- Weather correlations

### Birth, death and tag re-use (`lifespan.py`)

Tags are re-used within a season, so one bee_id can be several bees. A bee is a **uid**
(`bee_id + generation * 4096`, generations from `dftags`, see `uid.py`), and each uid gets its
own birth and death.

`lifespan.py` fits the changepoint model of `BirthEstimator` / `LifetimeEstimator` **exactly**:
the two daily detection rates (Beta priors) integrate out in closed form and the discrete
changepoint is summed over, so every uid of a season takes seconds instead of hours of MCMC.
It needs only numpy / pandas / scipy and imports nothing else from this package, so it also runs
as a plain script.

```python
from bb_metrics import lifespan as ls

# which tag numbers are free now (current bee dead >= margin days before the last complete day);
# also reconciles the tag log with the detections and calibrates the detection cut
res = ls.run_free_tags("daydatamat.csv", tag_log="tag_log.csv", out_dir="free_tags/")

# birth and death of every uid; model="two_step" is the legacy chain, "joint" fits both together
df_bd = ls.estimate_birth_death("daydatamat.csv", dftags=dftags, params=res["params"])

# drop-ins with the legacy series construction and output columns
df_beebirth = ls.estimate_birth_days_exact(dfday, estimator=mp.BirthEstimator())
df_beedeath = ls.estimate_death_days_exact(dfday, estimator=mp.LifetimeEstimator(), birth_days=df_beebirth)
```

```bash
python bb_metrics/lifespan.py daydatamat.csv --log tag_log.csv --out free_tags/
```

Differences from the PyMC chain in the new functions (the drop-ins keep the legacy behaviour):
days with missing or partial recording are masked instead of counted as "not seen"; "detected"
is a calibrated cut instead of 2,500/day, because decoding errors (above all from the twin tag,
same number on the other parity sheet) keep a dead tag well above that; a bee alive at the end
is right-censored instead of forced to die there; `p_real` gives the evidence for a real bee
against decoder noise.

## Module Overview

### Core Modules

- **`trajectories.py`** - Trajectory filtering, processing, and parquet conversion
- **`metrics_pipeline.py`** - High-level pipeline functions for pairing files and dispatching metric calculations
- **`metricsfunctions.py`** - Core metric computation functions (movement, spatial, comb histograms)
- **`feedercams.py`** - Feeder/exit camera detection processing and visit calculation
- **`calibration.py`** - Camera calibration, corner detection, pixel-to-cm conversion; legacy camera-level tag calibration (`calibrate_orientation`, `heading`, `load_orientation`, recorded per season in `saved_output/calibration/orientation.json`)
- **`rotation.py`** - Coordinate system rotation utilities
- **`lifespan.py`** - Exact birth/death changepoint posteriors per uid, tag-log reconciliation, detection-cut calibration, free-tag calls
- **`uid.py`** - uid (tag generation) assignment from the tag-introduction table
- **`tables.py`** - `load_metrics(period, cfg, start, end, hives, columns)`: the one way analyses read binned per-bee metrics (1/5/60 min). Filters files by time range, adds `uid`, uses `allmetrics-<period>.parquet` only when it is newer than every per-hour file. The returned columns are the contract, so the source can later become a Mosaic run without changing analyses
- **`events.py`** - the generic experimenter-event table (`hive, event_id, kind, t_start, t_end, cam, cell_id, x_px, y_px, notes`, analysis-frame location): `validate_events`, `load_events`, `snap_to_cells`. Parsing an experiment's own sheet stays in the experiment repo
- **`saved_output.py`** - `find`/`load` the newest version of a shared table in `saved_output/<folder>/` (LATEST, `vN/`, `_vN` files), `next_version`/`set_latest` for writing a new version, `questions_dir` for layer 2 output (`<basedir>/questions_output/<question>/`). Experiment repos pass their mount points as `candidates`

### Mosaic Subpackage

`bb_metrics.mosaic`, source folder `mosaic_adapter/`. Importing it needs the mosaic extra (see [Mosaic](#mosaic)).

- **`converter.py`** - the track converter `bb_metrics__hive_hour` (`HiveHour`, `HiveHourParams`), `file_bounds`, `resolve_uid`
- **`adapter.py`** - between a staged recording and the metric code: `season_config`, `configuration`, `grid_lookup`, `hour_files`, `hour_of`
- **`fingerprint.py`** - `METRIC_FILES`, `ADAPTER_FILES`, `package_fingerprint`, `adapter_fingerprint`: the digests that a recipe records and a run checks
- **`stage.py`** - `stage_window`, `repartition` and the `python -m bb_metrics.mosaic.stage` command; the names of a stage's files and folders (`alldetections_file_name`, `link_alldetections`, `camera_file_name`, `ALLDETECTIONS_DIR`, `CALIBRATION`, `GRID_TABLE`) and its checksum manifest (`source_sums_path`, `read_source_sums`, `write_source_sums`)
- **`build.py`** - the dataset, the feature definition, the product recipe and the provenance, and the `python -m bb_metrics.mosaic.build` command
- **`bbmetrics_five_minute.py`** - the source of the `bbmetrics-five-minute` feature, which mosaic stores in a dataset. The package does not import it
- **`parity.py`** - a direct BB Metrics run of the product and its comparison with a mosaic run
- **`results.py`** - reading a pipeline's step outputs from a dataset, and `run_mosaic`, which runs a `python -m mosaic` command
- **`synthetic.py`** - an invented hive, staged for tests

### Utility Modules

- **`datafunctions.py`** - Data loading, weather data, date parsing utilities, `GridLookup` class for comb substrate queries
- **`displayfunctions.py`** - Standardized plotting functions for metrics and time series

### Configuration

- **`config/`** - Config loader (`load_config()`, `default_label_config_path()`), `example_config.py` template, and shared `label_classes.json`. Experiment configs themselves live outside this repo.
- **`__init__.py`** - Config management (`set_config()`, `get_config()`, `load_config()`)

## Key Functions Reference

### Trajectory Processing

```python
# Process a single trajectory file
traj.process_file(
    input_path,
    output_path,
    cam_hive_map,
    dftags=None,
    min_num_obs=100,
    reprocess=False
)

# Filter speed jumps
df_filtered = traj.filter_speed_jumps(df, min_num_obs=100, max_speed=3.0)
```

### Metrics Calculation

```python
# Calculate metrics for a bee trajectory
metrics_dict = mfunc.compute_metrics_for_bee(
    df_bee,
    grid_lookup,
    comb_label_order,
    pixels_per_cm,
    save_xy_hist=True
)
```

### Feeder Camera Processing

```python
# Clean and standardize feeder camera detections
df_clean = fc.get_df_feedercam(df_raw, timezone="Europe/Berlin")

# Calculate average counts per video
df_avg = fc.get_average_counts_daily(df_detections, video_duration_seconds=30)
```

### Display Functions

```python
# Plot time series with treatment shading
bp.plot_feedercam_segments(ax, df, color='blue', whichcol='taggedcounts', gap_seconds=3660)
bp.shade_treatments(ax, treat_df, color='red', alpha=0.2)

# Format axes with date ranges
bp.common_plot_formatting(axes, startday, endday)
```

## Output Data Formats

### Trajectory Files

Parquet files with columns:
- `bee_id` - Unique bee identifier (ferwar format)
- `timestamp` - Detection timestamp
- `cam_id` - Camera ID
- `x_hive`, `y_hive` - Hive-centric coordinates (rotated, cm)
- `x_pixels`, `y_pixels` - Original pixel coordinates
- `orientation` - Measured tag orientation in radians (see optional step 1b)

### Metrics Files

`metrics-<time_division>-Hive_<H>_<start>Z--<end>Z.parquet`: one file per hive per hour, with one
row per bee per time segment that passed the detection gate. With `save_xy_hist=True` and
segments of at least 60 min, each file has a companion `xyhist-<time_division>-Hive_...h5`. The day
matrix (`daydatamat.csv`) aggregates the segment metrics per bee and local day.

Every column is defined in **[METRICS.md](METRICS.md)**.

### Visit Files

`df_feedervisits.parquet` / `df_exitvisits.parquet`, one row per visit: `bee_id`, `visit_id`,
`start_time`, `end_time`, `detection_count`, `cam_id`, `duration_seconds`. There is no `hive`
column; derive it from the last character of `cam_id`. See METRICS.md §5.

## Tips and Best Practices

1. **Always set config first**: Call `bb_metrics.set_config(cfg)` at the start of each notebook
2. **Use reprocess flags carefully**: Set `reprocess=False` to skip existing files and save time
3. **Parallel processing**: Adjust `num_processes` based on available CPU cores
4. **Memory management**: Process data in chunks for large datasets; use time segment filtering
5. **Treatment analysis**: Mark treatment days carefully, accounting for timezone differences
6. **Data quality**: Check for missing data periods and handle NaN values appropriately

## Troubleshooting

**Timezone issues**: Ensure all timestamps use consistent timezones (UTC or Europe/Berlin). Use `.tz_localize()` or `.tz_convert()` as needed.

**Missing files**: Check that trajectory files are paired correctly (two cameras per hive per time segment).

**Memory errors**: Reduce `num_processes`, process fewer files at once, or use coarser time divisions (5min instead of 1min).

**Speed jumps**: If too much data is filtered out, increase `max_speed` threshold in `filter_speed_jumps()`.

## Optional per-bee tag orientation (step 1b)

After processing trajectories, use `notebook_templates/1b_calibrate_tag_orientations.ipynb`.
Install the `orientation` extra for Parquet and compiled extraction. Each input must
be a single camera-hour with UTC timestamps and calibrated positions. Use one
consistent trajectory release. Explicitly choose `fixed` for current geometry or
`legacy_180` for old quarter-turn files affected by issue #1. The latter adds π
in memory. Never combine this with the legacy per-camera orientation JSON.

```python
from bb_metrics import tag_orientation as to

offsets = to.load_orientation_offsets(cfg, version="v1")
d = to.apply_orientation_correction(traj, offsets, cfg, convention="fixed")
```

The original `orientation` is the recorded tag angle. `orientation_tag` is its
geometrically correct analysis-frame value. `orientation_corrected` estimates
body orientation by adding the individual offset modulo 2π. Both are radians,
clockwise from image right. Missing, ambiguous and under-sampled estimates give
NaN. A large offset is flagged separately and can still be valid. `heading`
is direction of displacement, computed with `to.compute_heading(dx, dy)` at
the chosen scale, and is undefined for stationary points.

For each local introduction interval, the estimator pools all available hours
and camera sides. It uses straight movements of at least 1 cm in at most 3 s
(path straightness ≥ 0.8, gaps ≤ 0.5 s). At least 30 chords from 8 segments
are required. The signed circular mean of heading minus tag angle is the
correction. The 95% half-width uses 300 segment bootstrap samples. The population
mode (pilot circular kernel, individual half-width < 10°) and camera summaries
are diagnostics only. No population term is added or subtracted.

For reused tags, supply the introduction log and ambiguous (hive, new_uid)
pairs to `identity_intervals`. Before reuse the old carrier remains usable.
For simultaneous forward and backward mountings, inspect individual residuals
on separated tracks **before** assigning identities or fitting one offset.

```python
chords = to.extract_motion_chords(tracklets, convention="fixed", track_col="track_id")
tracks = to.track_diagnostics(chords)  # signed mean and axial concentration per track
```

A pooled mean can hide two opposing modes. The standard hourly trajectory
export drops track IDs. Use upstream tracklets with the same coordinate
columns for this check. The calibration makes no automatic identity assignments
based on mounting direction.

`save_calibration` creates a complete `saved_output/tag_orientation/vN/` with
the offset table, camera summary, parameters and optional plots. It never
changes LATEST. When no LATEST exists the shared loader selects the highest
version. Pin the version for reproducibility.
