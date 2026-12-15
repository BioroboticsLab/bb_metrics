# bb_metrics

Turns BeesBook tracking output (tracked detections from the hive cameras, plus feeder/exit Pi-camera
detections) into calibrated trajectories, per-bee behavioural metrics, visit tables, day matrices
and birth/death estimates. Experiment notebooks call it; `notebook_templates/` shows the intended
order (0 calibration/tags → 1 trajectories, feeder cams, comb, all-detections → 2 metrics → 3 analysis).

Read first:
- **METRICS.md**: what every metric column means, its units, thresholds and code location.
- **README.md**: pipeline walkthrough and API overview.

## Modules
- `trajectories.py`: tracked dills → per-camera-hour trajectory parquets (rotation, calibration, filters).
- `metrics_pipeline.py`: pairing files, dispatching metrics, visit tables, day matrix, day xyhist.
- `metricsfunctions.py`: per-segment metric computation (`get_metrics`, `datafile_to_metrics`).
- `datafunctions.py`: loading, timestamps, `infer_fps`, histograms, comb annotations/grids, `GridLookup`, weather.
- `feedercams.py`: Pi feeder/exit detections → daily parquets, avgcounts, hourly averages.
- `calibration.py`: corner points and px/cm from CVAT annotations; constant fallback tables; tag orientation calibration (`calibrate_orientation`, `heading`, `load_orientation` from `saved_output/calibration/orientation.json`).
- `rotation.py`: recording frame ↔ analysis frame (cw90).
- `lifespan.py`: exact birth/death changepoint model, tag-log reconciliation, free-tag calls.
- `uid.py`: `uid = bee_id + 4096 × generation` from the tag-introduction table.
- `tables.py`: `load_metrics` — the only way analyses should read binned metrics (keeps the source swappable for Mosaic later).
- `events.py`: generic experimenter-event table format (`validate_events`, `load_events`, `snap_to_cells`).
- `saved_output.py`: versioned shared tables in `saved_output/<folder>/` (`find`, `load`, `next_version`, `set_latest`) and `questions_dir` for layer 2 output. Used by all experiment repos; storage mounts are passed in as `candidates`, never stored here.
- `displayfunctions.py`: plotting helpers.
- `mosaic_adapter/` (package `bb_metrics.mosaic`, mapped by `package-dir`; needs the `[mosaic]` extra, Python 3.13+): the five-minute product as a mosaic dataset.
  - `converter.py`: track converter `bb_metrics__hive_hour`.
  - `adapter.py`: season config, `GridLookup` and hour files of a staged recording.
  - `fingerprint.py`: `METRIC_FILES` and `ADAPTER_FILES`, the files that the package and adapter digests cover.
  - `stage.py`: `stage_window`, `repartition`, command line; the names of a stage's files and folders (`alldetections_file_name`, `link_alldetections`, `camera_file_name`, `ALLDETECTIONS_DIR`, `CALIBRATION`, `GRID_TABLE`) and its checksum manifest (`source_sums_path`, `read_source_sums`, `write_source_sums`).
  - `build.py`: dataset, product recipe, provenance, command line.
  - `bbmetrics_five_minute.py`: the feature source that mosaic stores in a dataset. The package does not import it.
  - `parity.py`, `results.py`, `synthetic.py`: a direct run of the product, reading step outputs and `run_mosaic`, an invented hive.

## Conventions
- **Config.** Load it by path, then set it:
  `cfg = bb_metrics.load_config(path); bb_metrics.set_config(cfg)`. `load_config` caches by
  path, so restart the kernel after editing a config.
- **This repo is public.** Never add experiment configs, real storage paths, server names,
  weather-station ids or treatment schedules. `config/example_config.py` is the sanitized
  template.
- **Coordinates.** Raw detections, comb annotations and backgrounds are in the recording frame.
  Trajectories, metrics and comb grids are in the analysis frame, rotated by
  `cfg.camera_rotation` (`rotation.py`). `x_hive`/`y_hive` are cm from the corner point, and
  `y_hive` is negative on the comb.
- **Time.** Hive-camera data is UTC. Pi-camera data is Europe/Berlin. Day boundaries use local
  time. Parquet files may hold `[us]` or `[ns]` timestamps; compare in one unit (see `_to_ns` in
  `datafunctions.py`).
- **fps is inferred** from timestamps (`infer_fps`), not configured. Detection-count thresholds
  are expressed in tracked seconds and converted per file.
- **Recompute rules.** Most outputs are skipped when newer than their inputs (`update`/`recalc`),
  and `reprocess=True` forces a rebuild. `daydatamat.csv` and `dayxyhist.h5` are always
  overwritten. Comb grid changes do not change trajectory mtimes, so metrics need
  `reprocess=True` after them.
- **Fixed column order.** Do not reorder or rename metric columns. Downstream notebooks rely on
  the order (see the comment above `compute_frame_exit_metrics` in `get_metrics`).

## Development
- Tests import the package as `bb_metrics`. Run them from the parent directory with
  `python -m pytest bb_metrics/tests`, or from anywhere after `pip install -e .`.
  If `feedercams` tests fail with `'NoneType' object has no attribute 'timezone'`, the env has an
  old pytz (pulled in by meteostat). Fix with `pip install "pytz>=2024.2"`.
- `tests/mosaic` needs an environment with mosaic and bb_metrics installed
  (`pip install -e ".[mosaic]"`, Python 3.13+). It skips elsewhere.
- `fingerprint.METRIC_FILES` is the import closure of the calls that the five-minute feature
  makes, plus data files listed by hand (`config/label_classes.json`, also in the test's
  `EXTRA_FILES`). An import added inside the closure changes what the list must hold.
  `tests/mosaic/test_fingerprint.py` fails until the list matches it. A change of the list
  changes the package fingerprint, and the adapter fingerprint too, because `fingerprint.py`
  is in `ADAPTER_FILES`. Recipes built before the change are then refused. The feature's
  `def:` digest does not change.
  The converter's identity is `HiveHour.version` plus its params, not that digest: a change
  to `converter.py` or `uid.py` that changes converted rows bumps `HiveHour.version`
  (`tests/mosaic/test_converter.py` pins both files with it).
- When the API changes, update `notebook_templates/` and the README in the same change.
- When a metric definition or threshold changes, update METRICS.md.
