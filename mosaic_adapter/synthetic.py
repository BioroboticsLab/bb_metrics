# Copyright (c) 2026 jacobdavidson
# SPDX-License-Identifier: MIT
"""Write a synthetic hive in the staged layout, with controlled cases.

Six hours, 2025-09-10T20:00 to 2025-09-11T02:00 UTC, crossing local midnight
(22:00 UTC) and the UTC date. Two cameras at 6 fps, camera 1's clock offset by
half a frame. The tag table is synthetic. Configuration, calibration and grids
are invented, or copied from a real stage. Cases, by barcode:

- 101 oscillator: on camera 0 throughout, speed ``0.6 (1 + 0.8 sin(2 pi t / 3600))``
  cm/s, so the five-minute median speed oscillates once an hour (12 samples a
  cycle). Absent 23:30-23:45 UTC, a three-bin gap.
- 102 oscillator without a gap: the same speed on camera 0, for the spectrum.
- 1-N two-state bees: active (about 1 cm/s) or resting (about 0.05 cm/s), with
  dwell times of mean 40 minutes, one camera each. Seeded. N is 40 by default.
- 111 boundary stepper: a 3 cm step in 0.5 s across 21:59:59.75-22:00:00.25 and
  across 23:59:59.75-00:00:00.25, on camera 0, with neighbors more than 1 s away.
  It also has a detection exactly at 23:00:00.
- 112 A-B-A: camera 0, camera 1, camera 0 at 0.3 s spacing every 2 s, so no
  same-camera consecutive step exists.
- 113 equal timestamps: detected on both cameras at the same instant.
- 114 below the gate: 10 detections in one bin (the 5 s gate at 6 fps is 30).
- 115 reused barcode: present across UTC midnight; the tag table introduces 115
  again on 2025-09-11, so it is a new individual after 00:00 UTC.
- 300 untagged: a barcode no tag introduction names.

Camera 1 starts 7 minutes late in hour 21 and its file for hour 01 is absent.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import stage
from .adapter import season_config

START = pd.Timestamp("2025-09-10T20:00:00Z")
END = pd.Timestamp("2025-09-11T02:00:00Z")
FPS = 6.0
COLUMNS = [
    "timestamp",
    "x_pixels",
    "y_pixels",
    "orientation",
    "cam_id",
    "bee_id",
    "bee_id_confidence",
    "x_hive",
    "y_hive",
]
_MISSING_HOUR = pd.Timestamp("2025-09-11T01:00Z")
_GRID_SIZE = (4608, 5312)
_GRID_DOWNSAMPLE = 8
_LABELS = ["empty_cell", "open_brood", "capped_honey", "capped_brood", "other_cell"]
_CONFIG_NAME = "synthetic_season.py"
_CONFIG = """\
# Invented season configuration of the synthetic hive, derived from
# bb_metrics/config/example_config.py. Every value is a placeholder.
from pathlib import Path

import numpy as np
import pandas as pd

from bb_metrics.config import default_label_config_path

year = 2000
startday = pd.Timestamp(2025, 9, 10)
endday = pd.Timestamp(2025, 9, 11)
hives = ("A",)
hive_cam_map = {"A": (0, 1)}
cam_hive_map = {cam: hive for hive, cams in hive_cam_map.items() for cam in cams}

basedir = Path(__file__).resolve().parent
traj_outdir = basedir / "trajectory_data"
metrics_dir = basedir / "metrics"
saved_output_dir = basedir / "saved_output"
comb_images_root = basedir / "comb_background"
calib_xml_dir = comb_images_root / "corner_and_frame_annotations"
annotations_dir = comb_images_root / "annotations"
annotation_grids_dir = comb_images_root / "annotation_grids"
label_config_path = default_label_config_path()

offset_div_cm = 23.2
frame_width_cm = 37.6
ypixels, xpixels = (5312, 4608)
camera_rotation = "cw90"
pixels_per_bin = 225
numxbins = np.round(2 * xpixels / pixels_per_bin).astype(int)
numybins = np.round(ypixels / pixels_per_bin).astype(int)
numxbins = numxbins + (numxbins % 2)
x_edges = np.linspace(0, 2 * xpixels, numxbins + 1)
y_edges = np.linspace(0, ypixels, numybins + 1)

alldaytimestamps = pd.date_range(start=startday, end=endday, freq="D")
day_numbers = alldaytimestamps.date
day_to_number = {day: idx for idx, day in enumerate(day_numbers)}
number_to_day = {idx: day for idx, day in enumerate(day_numbers)}
"""


def _clock(cam: int, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    """Frame times of a camera in seconds since START."""
    offset = 0.5 / FPS if cam == 1 else 0.0
    t0, t1 = (start - START).total_seconds(), (end - START).total_seconds()
    k = np.arange(np.ceil((t0 - offset) * FPS), np.ceil((t1 - offset) * FPS))
    return k / FPS + offset


def _rows(
    bee: int, cam: int, t: np.ndarray, x: np.ndarray, y: np.ndarray
) -> pd.DataFrame:
    """Return the detections of one barcode on one camera."""
    return pd.DataFrame(
        {"t": t, "cam_id": cam, "bee_id": bee, "x_hive": x, "y_hive": y}
    )


def _walk(
    rng: np.random.Generator, t: np.ndarray, speed: np.ndarray, x0: float, y0: float
) -> tuple[np.ndarray, np.ndarray]:
    """Positions of a walk with the given speed per step, reflected inside the comb."""
    dt = np.diff(t, prepend=t[0])
    heading = np.cumsum(rng.normal(0, 0.4, len(t)))
    x, y = np.empty(len(t)), np.empty(len(t))
    px, py = x0, y0
    for i in range(len(t)):
        px += speed[i] * dt[i] * np.cos(heading[i])
        py += speed[i] * dt[i] * np.sin(heading[i])
        px = 2 - px if px < 1 else (72 - px if px > 36 else px)
        py = -90 - py if py < -45 else (-4 - py if py > -2 else py)
        x[i], y[i] = px, py
    return x, y


def detections(rng: np.random.Generator, two_state_bees: int = 40) -> pd.DataFrame:
    """Return the synthetic hive's detections, one row each.

    Args:
        rng: The generator that draws the two-state bees and the walks. The
            order of the draws is part of the table.
        two_state_bees: How many two-state bees, barcodes 1 to this number.

    Returns:
        The detections with the staged columns and the seconds since START in
        ``t``.
    """
    parts = []
    # Two-state bees.
    for bee in range(1, two_state_bees + 1):
        cam = bee % 2
        t = _clock(cam, START, END)
        state = np.zeros(len(t), dtype=bool)
        edge, active = 0.0, bool(rng.integers(2))
        while edge < t[-1]:
            dwell = rng.exponential(2400.0)
            state[(t >= edge) & (t < edge + dwell)] = active
            edge, active = edge + dwell, not active
        speed = np.where(state, rng.gamma(4, 0.25, len(t)), rng.gamma(2, 0.025, len(t)))
        x, y = _walk(rng, t, speed, rng.uniform(5, 30), rng.uniform(-40, -8))
        parts.append(_rows(bee, cam, t, x, y))
    # Oscillator: circle of radius 5 cm, speed 0.6 (1 + 0.8 sin(2 pi t / 3600)).
    t = _clock(0, START, END)
    absent = (t >= (pd.Timestamp("2025-09-10T23:30Z") - START).total_seconds()) & (
        t < (pd.Timestamp("2025-09-10T23:45Z") - START).total_seconds()
    )
    phase = (
        0.6 * t - 0.6 * 0.8 * 3600 / (2 * np.pi) * (np.cos(2 * np.pi * t / 3600) - 1)
    ) / 5.0
    parts.append(_rows(102, 0, t, 10 + 5 * np.cos(phase), -12 + 5 * np.sin(phase)))
    t, phase = t[~absent], phase[~absent]
    parts.append(_rows(101, 0, t, 18 + 5 * np.cos(phase), -24 + 5 * np.sin(phase)))
    # Boundary stepper.
    t_list, x_list = [], []
    for edge in ("2025-09-10T22:00Z", "2025-09-11T00:00Z"):
        e = (pd.Timestamp(edge) - START).total_seconds()
        t_list += [e - 10.0, e - 0.25, e + 0.25, e + 10.0]
        x_list += [10.0, 10.0, 13.0, 13.0]
    t_list.append((pd.Timestamp("2025-09-10T23:00Z") - START).total_seconds())
    x_list.append(20.0)
    parts.append(
        _rows(111, 0, np.array(t_list), np.array(x_list), np.full(len(t_list), -20.0))
    )
    # A-B-A, every 2 s for 20 minutes from 20:30.
    base = (pd.Timestamp("2025-09-10T20:30Z") - START).total_seconds() + np.arange(
        0, 1200, 2.0
    )
    for offset, cam in ((0.0, 0), (0.3, 1), (0.6, 0)):
        parts.append(
            _rows(112, cam, base + offset, 15 + offset, np.full(len(base), -30.0))
        )
    # Equal timestamps on both cameras, once a second for 10 minutes from 21:30.
    base = (pd.Timestamp("2025-09-10T21:30Z") - START).total_seconds() + np.arange(
        0, 600, 1.0
    )
    for cam in (0, 1):
        parts.append(
            _rows(
                113,
                cam,
                base,
                np.full(len(base), 25.0 + cam),
                np.full(len(base), -10.0),
            )
        )
    # Below the gate: 10 detections in the 20:40 bin.
    t = (pd.Timestamp("2025-09-10T20:40Z") - START).total_seconds() + np.arange(
        10
    ) / FPS
    parts.append(_rows(114, 0, t, np.full(10, 8.0), np.full(10, -8.0)))
    # Reused barcode across UTC midnight, 23:00-01:00, camera 1.
    t = _clock(1, pd.Timestamp("2025-09-10T23:00Z"), pd.Timestamp("2025-09-11T01:00Z"))
    x, y = _walk(rng, t, np.full(len(t), 0.4), 20.0, -30.0)
    parts.append(_rows(115, 1, t, x, y))
    # Untagged barcode, 20:00-21:00, camera 0.
    t = _clock(0, START, pd.Timestamp("2025-09-10T21:00Z"))
    x, y = _walk(rng, t, np.full(len(t), 0.3), 30.0, -15.0)
    parts.append(_rows(300, 0, t, x, y))
    df = pd.concat(parts, ignore_index=True)
    df["timestamp"] = START + pd.to_timedelta(
        np.round(df["t"] * 1e6).astype("int64"), unit="us"
    )
    df["timestamp"] = df["timestamp"].astype("datetime64[us, UTC]")
    df["x_pixels"] = (300 + df["x_hive"] * 110).round().astype("int64")
    df["y_pixels"] = (200 - df["y_hive"] * 105).round().astype("int64")
    df["orientation"] = 0.0
    df["bee_id_confidence"] = 1.0
    late = (
        (df["cam_id"] == 1)
        & (df["timestamp"] >= pd.Timestamp("2025-09-10T21:00Z"))
        & (df["timestamp"] < pd.Timestamp("2025-09-10T21:07Z"))
    )
    return df[~late]


def _write_camera_file(part: pd.DataFrame, path: Path) -> None:
    """Write the detections *part* sorted as one staged camera file."""
    part.sort_values(["timestamp", "bee_id"])[COLUMNS].to_parquet(path, index=False)


def _write_invented_assets(out: Path) -> None:
    """Write an invented season config, calibration and comb grids under *out*."""
    (out / _CONFIG_NAME).write_text(_CONFIG)
    calibration = out / "saved_output/calibration"
    calibration.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "cam": [0, 1],
            "midday_utc": ["2025-09-01T12:00:00Z"] * 2,
            "corner_x": [300.0, 300.0],
            "corner_y": [200.0, 200.0],
        }
    ).to_csv(out / stage.CALIBRATION[0], index=False)
    pd.DataFrame({"cam": [0, 1], "pixels_per_cm": [110.0, 110.0]}).to_csv(
        out / stage.CALIBRATION[1], index=False
    )
    grids = out / stage.GRID_TABLE
    grids.parent.mkdir(parents=True, exist_ok=True)
    width, height = _GRID_SIZE
    gx, gy = np.meshgrid(
        np.arange(width // _GRID_DOWNSAMPLE), np.arange(height // _GRID_DOWNSAMPLE)
    )
    label_grid = (((gx // 40) + (gy // 40)) % len(_LABELS)).astype("uint8")
    names = []
    for cam in (0, 1):
        name = f"grid_cam{cam}_20250901_ds_{_GRID_DOWNSAMPLE}.npz"
        np.savez_compressed(
            grids.parent / name,
            label_grid=label_grid,
            ds=np.array(_GRID_DOWNSAMPLE),
            width=np.array(width),
            height=np.array(height),
            label_order=np.array(_LABELS),
            frame=np.array("analysis"),
        )
        names.append(name)
    pd.DataFrame(
        {
            "timestamp": pd.Timestamp("2025-09-01T12:00:00Z"),
            "cam": [0, 1],
            "grid_path": names,
        }
    ).to_parquet(grids, index=False)


def _copy_assets(source: Path, out: Path) -> None:
    """Copy the season config, calibration and comb grids of the stage *source*."""
    config = season_config(source)
    names = [config.name, *stage.CALIBRATION, stage.GRID_TABLE]
    for name in names:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, out / name)
    grids = pd.read_parquet(out / stage.GRID_TABLE)
    for path in grids["grid_path"]:
        name = f"comb_background/annotation_grids/{Path(path).name}"
        shutil.copyfile(source / name, out / name)


def write_stage(
    out: Path,
    seed: int = 20251,
    assets_from: Path | None = None,
    two_state_bees: int = 40,
    only_missing: bool = False,
) -> None:
    """Write the synthetic hive as a stage under *out*.

    Args:
        out: The staged root to write.
        seed: The seed of the generator that draws the hive.
        assets_from: A real stage whose one season config, calibration and comb
            grids are copied. Without it, invented ones are written.
        two_state_bees: How many two-state bees the hive holds.
        only_missing: Write camera 1's file for hour 01 alone, the one the full
            stage leaves out, and nothing else.
    """
    table = detections(np.random.default_rng(seed), two_state_bees)
    traj = out / "trajectory_data"
    traj.mkdir(parents=True, exist_ok=True)
    if only_missing:
        part = table[(table["cam_id"] == 1) & (table["timestamp"] >= _MISSING_HOUR)]
        _write_camera_file(
            part,
            traj
            / stage.camera_file_name(
                1, _MISSING_HOUR, _MISSING_HOUR + pd.Timedelta(hours=1)
            ),
        )
        return
    if assets_from is None:
        _write_invented_assets(out)
    else:
        _copy_assets(assets_from, out)
    (out / "saved_output/tags").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "tag_start": [1, 115],
            "tag_end": [200, 115],
            "tag_start2": [np.nan, np.nan],
            "tag_end2": [np.nan, np.nan],
            "Hive": ["A", "A"],
            "Date": ["2025-09-01", "2025-09-11"],
        }
    ).to_csv(out / "saved_output/tags/dftags.csv", index=False)
    for hour in pd.date_range(START, END, freq="h", inclusive="left"):
        nxt = hour + pd.Timedelta(hours=1)
        for cam in (0, 1):
            if cam == 1 and hour == _MISSING_HOUR:
                continue
            part = table[
                (table["cam_id"] == cam)
                & (table["timestamp"] >= hour)
                & (table["timestamp"] < nxt)
            ]
            _write_camera_file(part, traj / stage.camera_file_name(cam, hour, nxt))
    stage.write_source_sums(out)
