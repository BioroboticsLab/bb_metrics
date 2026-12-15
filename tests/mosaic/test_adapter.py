# Copyright (c) 2026 jacobdavidson
# SPDX-License-Identifier: MIT
"""The adapter between a staged recording and the metric code."""

from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("mosaic.core.track_converter")

from bb_metrics.mosaic import adapter

CONFIG = """\
import pandas as pd

year = 2030
hives = ("A",)
basedir = None
startday = pd.Timestamp(2030, 1, 1)
endday = pd.Timestamp(2030, 1, 2)
"""


def staged_root(tmp_path: Path, configs: tuple[str, ...] = ("season.py",)) -> Path:
    root = tmp_path / "stage"
    root.mkdir()
    for name in configs:
        (root / name).write_text(CONFIG)
    return root


def test_season_config_is_the_one_python_file_at_the_root(tmp_path):
    root = staged_root(tmp_path, ("anything.py",))
    (root / "notes.txt").write_text("not a config")
    assert adapter.season_config(root) == root / "anything.py"


@pytest.mark.parametrize("names", [(), ("one.py", "two.py")])
def test_season_config_refuses_zero_and_two_python_files(tmp_path, names):
    root = staged_root(tmp_path, names)
    with pytest.raises(ValueError, match="expected one"):
        adapter.season_config(root)


def test_configuration_points_every_path_at_the_root(tmp_path):
    root = staged_root(tmp_path)
    metrics = tmp_path / "metrics"
    cfg = adapter.configuration(
        root,
        metrics,
        pd.Timestamp("2030-05-01T09:00Z"),
        pd.Timestamp("2030-05-01T10:00Z"),
    )
    assert cfg.basedir == root
    assert cfg.traj_outdir == root / "trajectory_data"
    assert cfg.saved_output_dir == root / "saved_output"
    assert cfg.comb_images_root == root / "comb_background"
    assert cfg.annotation_grids_dir == root / "comb_background" / "annotation_grids"
    assert cfg.annotations_dir == root / "comb_background" / "annotations"
    assert cfg.calib_xml_dir == (
        root / "comb_background" / "corner_and_frame_annotations"
    )
    assert cfg.trackdir == root / "results" / "data_tracked"
    assert cfg.alldetectiondir == root / "results" / "data_alldetections"
    assert cfg.metrics_dir == metrics
    assert cfg.year == 2030


def test_configuration_sets_the_days_from_the_window_in_local_time(tmp_path):
    root = staged_root(tmp_path)
    cfg = adapter.configuration(
        root,
        tmp_path / "metrics",
        pd.Timestamp("2030-05-01T21:00Z"),
        pd.Timestamp("2030-05-01T23:00Z"),
    )
    assert cfg.startday == pd.Timestamp("2030-05-01")
    assert cfg.endday == pd.Timestamp("2030-05-02")
    assert list(cfg.day_numbers) == [
        pd.Timestamp("2030-05-01").date(),
        pd.Timestamp("2030-05-02").date(),
    ]
    assert cfg.day_to_number == {
        pd.Timestamp("2030-05-01").date(): 0,
        pd.Timestamp("2030-05-02").date(): 1,
    }
    assert cfg.number_to_day[1] == pd.Timestamp("2030-05-02").date()


def test_the_window_end_is_exclusive(tmp_path):
    root = staged_root(tmp_path)
    cfg = adapter.configuration(
        root,
        tmp_path / "metrics",
        pd.Timestamp("2030-05-01T20:00Z"),
        pd.Timestamp("2030-05-01T22:00Z"),
    )
    assert cfg.endday == pd.Timestamp("2030-05-01")


def test_hour_files_lists_the_present_camera_files(tmp_path):
    zero = tmp_path / "Cam_0_2030-05-01T10_00_00Z--2030-05-01T11_00_00Z.parquet"
    one = tmp_path / zero.name.replace("Cam_0_", "Cam_1_")
    zero.write_bytes(b"")
    assert adapter.hour_files(zero) == [zero]
    one.write_bytes(b"")
    assert adapter.hour_files(zero) == [zero, one]
    zero.unlink()
    assert adapter.hour_files(zero) == [one]


def test_hour_of_is_the_hour_the_file_name_declares(tmp_path):
    zero = tmp_path / "Cam_0_2030-05-01T10_00_00Z--2030-05-01T11_00_00Z.parquet"
    assert adapter.hour_of(zero) == (
        pd.Timestamp("2030-05-01T10:00:00Z"),
        pd.Timestamp("2030-05-01T11:00:00Z"),
    )
