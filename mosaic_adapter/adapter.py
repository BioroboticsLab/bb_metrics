# Copyright (c) 2026 jacobdavidson
# SPDX-License-Identifier: MIT
"""Point a season's BB Metrics configuration at a staged root."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import bb_metrics
import pandas as pd
from bb_metrics import datafunctions

from .converter import file_bounds


def season_config(root: Path) -> Path:
    """The one ``*.py`` season config at the staged *root*."""
    found = sorted(root.glob("*.py"))
    if len(found) != 1:
        raise ValueError(
            f"expected one *.py in {root}, found {[p.name for p in found]}"
        )
    return found[0]


def configuration(
    root: Path, metrics_dir: Path, start: pd.Timestamp, end: pd.Timestamp
) -> SimpleNamespace:
    """Return the package config with every path under the staged *root*."""
    original = bb_metrics.load_config(season_config(root))
    cfg = SimpleNamespace(
        **{k: v for k, v in vars(original).items() if not k.startswith("__")}
    )
    cfg.basedir = root
    cfg.traj_outdir = root / "trajectory_data"
    cfg.saved_output_dir = root / "saved_output"
    cfg.comb_images_root = root / "comb_background"
    cfg.annotation_grids_dir = cfg.comb_images_root / "annotation_grids"
    cfg.annotations_dir = cfg.comb_images_root / "annotations"
    cfg.calib_xml_dir = cfg.comb_images_root / "corner_and_frame_annotations"
    cfg.trackdir = root / "results/data_tracked"
    cfg.alldetectiondir = root / "results/data_alldetections"
    cfg.metrics_dir = metrics_dir
    cfg.startday = start.tz_convert("Europe/Berlin").tz_localize(None).normalize()
    cfg.endday = (
        (end - pd.Timedelta(nanoseconds=1))
        .tz_convert("Europe/Berlin")
        .tz_localize(None)
        .normalize()
    )
    cfg.alldaytimestamps = pd.date_range(cfg.startday, cfg.endday)
    cfg.day_numbers = cfg.alldaytimestamps.date
    cfg.day_to_number = {day: i for i, day in enumerate(cfg.day_numbers)}
    cfg.number_to_day = dict(enumerate(cfg.day_numbers))
    return cfg


def grid_lookup(cfg: SimpleNamespace) -> datafunctions.GridLookup:
    """The package's comb-grid lookup over the staged dated grids."""
    annotations = pd.read_parquet(
        cfg.annotation_grids_dir / "annotation_grids_ds_8.parquet"
    )
    annotations["grid_path"] = [
        str(cfg.annotation_grids_dir / Path(p).name) for p in annotations["grid_path"]
    ]
    lookup = datafunctions.GridLookup(annotations)
    lookup.check_frame("analysis")
    return lookup


def hour_files(cam0: Path) -> list[Path]:
    """The camera files of the hour that *cam0* names, present ones only."""
    files = [cam0, cam0.with_name(cam0.name.replace("Cam_0_", "Cam_1_", 1))]
    return [f for f in files if f.exists()]


def hour_of(cam0: Path) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The UTC hour that the name of *cam0* declares."""
    return file_bounds(cam0)
