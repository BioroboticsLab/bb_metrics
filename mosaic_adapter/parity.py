# Copyright (c) 2026 jacobdavidson
# SPDX-License-Identifier: MIT
"""Compare the five-minute product through mosaic with a direct BB Metrics run.

The direct run calls ``datafile_to_metrics`` on each staged hour with the same
config, period, gate and density inputs, outside mosaic, and reads the package
product back with ``tables.load_metrics``. The comparison matches sorted keys,
finite values within a tolerance and missing-value masks, and checks that each
detection was counted once.
"""

from __future__ import annotations

from pathlib import Path

import bb_metrics
import numpy as np
import pandas as pd
from bb_metrics import metricsfunctions, tables

from . import adapter
from .stage import link_alldetections

_KEYS = ["bee_id", "timestamp_start"]


def direct_product(
    stage: Path,
    out: Path,
    density: bool,
    period: str,
    min_track_seconds: float,
    min_num_detections: int | None,
    hive: str = "A",
) -> pd.DataFrame:
    """Run BB Metrics on each staged hour and read its product back.

    Args:
        stage: The staged root.
        out: The folder that receives one working folder per hour.
        density: Link the stage's all-detections files, so the density columns
            can be finite.
        period: The bin length, such as ``"5min"``.
        min_track_seconds: The tracked seconds that set the detection gate
            when *min_num_detections* is ``None``.
        min_num_detections: The detection gate, or ``None`` to derive it.
        hive: The hive to compute.

    Returns:
        The package's rows of every hour that wrote a product.

    Raises:
        ValueError: No hour wrote a product.
    """
    frames = []
    for cam0 in sorted((stage / "trajectory_data").glob("Cam_0_*.parquet")):
        start, end = adapter.hour_of(cam0)
        target = out / cam0.stem
        target.mkdir(parents=True, exist_ok=True)
        if density and not (target / "alldetections").exists():
            link_alldetections(stage, target / "alldetections", hive, start, end)
        cfg = adapter.configuration(stage, target, start, end)
        bb_metrics.set_config(cfg)
        status = metricsfunctions.datafile_to_metrics(
            hive,
            start,
            end,
            adapter.hour_files(cam0),
            True,
            period,
            min_num_detections,
            min_track_seconds,
            False,
            target,
            grid_lookup=adapter.grid_lookup(cfg),
        )
        if status == "written":
            frames.append(
                tables.load_metrics(
                    period, cfg, start, end, hives=[hive], use_combined=False
                )
            )
    if not frames:
        raise ValueError(f"no staged hour of {stage} wrote a product")
    return pd.concat(frames, ignore_index=True)


def compare(product: pd.DataFrame, reference: pd.DataFrame, tolerance: float) -> dict:
    """Compare a product with a reference, key by key and column by column.

    Rows match on ``bee_id`` and ``timestamp_start``. Each numeric column of the
    reference that the product also holds is compared on its missing-value mask
    and on the largest absolute difference of the finite values. Other columns
    compare as text.

    Args:
        product: The rows to check. Its ``num_detections`` and ``tracks_count``
            columns, when both exist, are compared with each other.
        reference: The rows to check against.
        tolerance: The largest absolute difference that counts as equal. Zero
            demands exact equality.

    Returns:
        A report with the row counts and ``keys_equal``. When the keys match it
        adds a ``columns`` entry per column, ``all_within_tolerance`` and, when
        the product holds both count columns,
        ``num_detections_equal_tracks_count``. When the keys differ it adds the
        ``only_mosaic`` and ``only_direct`` counts and stops there.
    """
    a = product.assign(
        timestamp_start=pd.to_datetime(product["timestamp_start"], utc=True)
    )
    b = reference.assign(
        timestamp_start=pd.to_datetime(reference["timestamp_start"], utc=True)
    )
    a = a.sort_values(_KEYS).reset_index(drop=True)
    b = b.sort_values(_KEYS).reset_index(drop=True)
    report: dict = {"rows_mosaic": len(a), "rows_direct": len(b)}
    report["duplicate_keys_mosaic"] = int(a.duplicated(_KEYS).sum())
    report["keys_equal"] = bool(
        len(a) == len(b) and (a[_KEYS].to_numpy() == b[_KEYS].to_numpy()).all()
    )
    if not report["keys_equal"]:
        merged = a[_KEYS].merge(b[_KEYS], how="outer", indicator=True)
        report["only_mosaic"] = int((merged["_merge"] == "left_only").sum())
        report["only_direct"] = int((merged["_merge"] == "right_only").sum())
        return report
    columns = {}
    for column in b.columns:
        if column in _KEYS or column not in a or column == "hive":
            continue
        x, y = a[column], b[column]
        if not (pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y)):
            columns[column] = {"equal": bool((x.astype(str) == y.astype(str)).all())}
            continue
        x, y = x.to_numpy(dtype="float64"), y.to_numpy(dtype="float64")
        mask_equal = bool((np.isnan(x) == np.isnan(y)).all())
        both = ~np.isnan(x) & ~np.isnan(y)
        diff = float(np.max(np.abs(x[both] - y[both]))) if both.any() else 0.0
        columns[column] = {
            "nan_mask_equal": mask_equal,
            "max_abs_diff": diff,
            "within_tolerance": mask_equal and diff <= tolerance,
            "nan_count": int(np.isnan(y).sum()),
        }
    report["columns"] = columns
    report["all_within_tolerance"] = all(
        c.get("within_tolerance", c.get("equal", False)) for c in columns.values()
    )
    if "num_detections" in a and "tracks_count" in a:
        report["num_detections_equal_tracks_count"] = bool(
            (a["num_detections"].to_numpy() == a["tracks_count"].to_numpy()).all()
        )
    return report
