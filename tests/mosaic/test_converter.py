# Copyright (c) 2026 jacobdavidson
# SPDX-License-Identifier: MIT
"""The hive-hour track converter, on small invented camera tables."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mosaic.core.track_converter")

import bb_metrics.uid
from bb_metrics.mosaic import converter
from mosaic.core.track_converter import (
    EntryHints,
    get_track_converter,
    track_converter_origin,
)

ORIGIN = "2030-05-01T00:00:00Z"
HOUR = "2030-05-01T10_00_00Z--2030-05-01T11_00_00Z"
HINTS = EntryHints(group="hive-a", sequence="hour-10")


def camera_name(camera: int, hour: str = HOUR) -> str:
    return f"Cam_{camera}_{hour}.parquet"


def write_camera(
    folder: Path,
    camera: int,
    rows: list[tuple[str, int, float, float]],
    hour: str = HOUR,
) -> Path:
    """Write one camera file from ``(timestamp, bee_id, x, y)`` rows."""
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [row[0] for row in rows], utc=True, format="ISO8601"
            ),
            "cam_id": camera,
            "bee_id": [row[1] for row in rows],
            "x_hive": [row[2] for row in rows],
            "y_hive": [row[3] for row in rows],
        }
    )
    path = folder / camera_name(camera, hour)
    frame.to_parquet(path, index=False)
    return path


def write_tags(folder: Path, introductions: list[tuple[int, int, str]]) -> Path:
    """Write a tag table from ``(first barcode, last barcode, date)`` rows of hive A."""
    table = pd.DataFrame(
        {
            "tag_start": [row[0] for row in introductions],
            "tag_end": [row[1] for row in introductions],
            "tag_start2": np.nan,
            "tag_end2": np.nan,
            "Hive": "A",
            "Date": [row[2] for row in introductions],
        }
    )
    path = folder / "tags.csv"
    table.to_csv(path, index=False)
    return path


def params(tags_csv: Path, origin: str = ORIGIN) -> converter.HiveHourParams:
    return converter.HiveHourParams(origin=origin, tags_csv=str(tags_csv), hive="A")


def convert(path: Path, tags_csv: Path, origin: str = ORIGIN) -> pd.DataFrame:
    return converter.HiveHour().convert(path, params(tags_csv, origin), HINTS)


def test_mosaic_finds_the_converter_by_its_entry_point():
    found = get_track_converter("bb_metrics__hive_hour")
    assert isinstance(found, converter.HiveHour)
    origin = track_converter_origin("bb_metrics__hive_hour")
    assert origin is not None
    assert origin.distribution == "bb_metrics"
    assert origin.value == "bb_metrics.mosaic.converter:HiveHour"


def test_the_converter_names_its_format_and_version():
    assert converter.HiveHour.src_format == "bb_metrics__hive_hour"
    assert converter.HiveHour.version == "0.2"


def test_file_bounds_reads_a_camera_file_name():
    start, end = converter.file_bounds(Path(camera_name(0)))
    assert start == pd.Timestamp("2030-05-01T10:00:00Z")
    assert end == pd.Timestamp("2030-05-01T11:00:00Z")


def test_file_bounds_refuses_another_name():
    with pytest.raises(ValueError, match="not a BeesBook trajectory file name"):
        converter.file_bounds(Path("detections_2030-05-01.parquet"))


def test_rows_outside_the_hour_are_dropped(tmp_path):
    path = write_camera(
        tmp_path,
        0,
        [
            ("2030-05-01T09:59:59.5Z", 1, 1.0, 1.0),
            ("2030-05-01T10:00:00Z", 1, 2.0, 2.0),
            ("2030-05-01T10:59:59.5Z", 1, 3.0, 3.0),
            ("2030-05-01T11:00:00Z", 1, 4.0, 4.0),
        ],
    )
    out = convert(path, write_tags(tmp_path, [(1, 5, "2030-04-01")]))
    assert out["X"].tolist() == [2.0, 3.0]


def test_frame_is_microseconds_and_time_is_seconds_since_the_origin(tmp_path):
    path = write_camera(tmp_path, 0, [("2030-05-01T10:00:01.5Z", 1, 2.0, 3.0)])
    out = convert(path, write_tags(tmp_path, [(1, 5, "2030-04-01")]))
    assert out["frame"].tolist() == [36_001_500_000]
    assert out["time"].tolist() == [36_001.5]
    assert out["X"].tolist() == [2.0]
    assert out["Y"].tolist() == [3.0]
    assert out["group"].tolist() == ["hive-a"]
    assert out["sequence"].tolist() == ["hour-10"]


def test_both_cameras_pool_in_time_order(tmp_path):
    zero = write_camera(tmp_path, 0, [("2030-05-01T10:00:02Z", 1, 1.0, 1.0)])
    write_camera(tmp_path, 1, [("2030-05-01T10:00:01Z", 2, 2.0, 2.0)])
    out = convert(zero, write_tags(tmp_path, [(1, 5, "2030-04-01")]))
    assert out["cam_id"].tolist() == [1, 0]
    assert out["bee_id"].tolist() == [2, 1]
    assert out["time"].tolist() == [36_001.0, 36_002.0]


def test_a_missing_camera_one_companion_converts_one_side(tmp_path):
    zero = write_camera(tmp_path, 0, [("2030-05-01T10:00:02Z", 1, 1.0, 1.0)])
    out = convert(zero, write_tags(tmp_path, [(1, 5, "2030-04-01")]))
    assert out["cam_id"].tolist() == [0]


def test_the_companion_is_the_camera_one_file_of_the_hour(tmp_path):
    zero = tmp_path / camera_name(0)
    assert converter.HiveHour().companion_files(zero) == (tmp_path / camera_name(1),)


def test_two_rows_of_one_uid_at_one_timestamp_are_both_dropped_and_counted(
    tmp_path, capsys
):
    """Another UID at that timestamp and that UID at another timestamp survive."""
    zero = write_camera(
        tmp_path,
        0,
        [
            ("2030-05-01T10:00:01Z", 1, 1.0, 1.0),
            ("2030-05-01T10:00:01Z", 2, 3.0, 3.0),
            ("2030-05-01T10:00:02Z", 2, 5.0, 5.0),
            ("2030-05-01T10:00:03Z", 1, 6.0, 6.0),
        ],
    )
    write_camera(tmp_path, 1, [("2030-05-01T10:00:01Z", 1, 9.0, 9.0)])
    out = convert(zero, write_tags(tmp_path, [(1, 5, "2030-04-01")]))
    assert out["bee_id"].tolist() == [2, 2, 1]
    assert out["X"].tolist() == [3.0, 5.0, 6.0]
    assert capsys.readouterr().out == (
        "[bb_metrics] hour-10: dropped 2 rows sharing a timestamp with another row "
        "of the same UID\n"
    )


def test_a_reintroduced_barcode_gets_the_next_generation_after_its_date(tmp_path):
    tags = write_tags(tmp_path, [(1, 200, "2030-04-01"), (115, 115, "2030-05-02")])
    before_hour = "2030-05-01T23_00_00Z--2030-05-02T00_00_00Z"
    after_hour = "2030-05-02T00_00_00Z--2030-05-02T01_00_00Z"
    earlier = write_camera(
        tmp_path, 0, [("2030-05-01T23:30:00Z", 115, 1.0, 1.0)], hour=before_hour
    )
    later = write_camera(
        tmp_path, 0, [("2030-05-02T00:30:00Z", 115, 1.0, 1.0)], hour=after_hour
    )
    assert convert(earlier, tags)["id"].tolist() == [115]
    assert convert(later, tags)["id"].tolist() == [115 + 4096]


def test_an_untagged_barcode_keeps_its_barcode_and_is_unresolved(tmp_path):
    path = write_camera(
        tmp_path,
        0,
        [
            ("2030-05-01T10:00:01Z", 3, 1.0, 1.0),
            ("2030-05-01T10:00:02Z", 300, 2.0, 2.0),
        ],
    )
    out = convert(path, write_tags(tmp_path, [(1, 5, "2030-04-01")]))
    assert out["id"].tolist() == [3, 300]
    assert out["uid_resolved"].tolist() == [1, 0]


def test_the_output_keeps_the_camera_and_the_utc_timestamp(tmp_path):
    path = write_camera(tmp_path, 0, [("2030-05-01T10:00:01Z", 3, 1.0, 1.0)])
    out = convert(path, write_tags(tmp_path, [(1, 5, "2030-04-01")]))
    expected = pd.Timestamp("2030-05-01T10:00:01Z").value
    assert out["timestamp_ns"].tolist() == [expected]
    assert out["cam_id"].tolist() == [0]
    assert out["bee_id"].tolist() == [3]


def test_a_blank_origin_is_refused_and_names_the_parameter(tmp_path):
    path = write_camera(tmp_path, 0, [("2030-05-01T10:00:01Z", 3, 1.0, 1.0)])
    tags = write_tags(tmp_path, [(1, 5, "2030-04-01")])
    assert converter.HiveHourParams().origin == ""
    for origin in ("", "   "):
        with pytest.raises(ValueError, match="origin"):
            convert(path, tags, origin=origin)


CONVERSION_PIN = "3bc7f6a7454eaa3b9046d34b6aacc2b82f5088b24aa60c21f765fff4af1a352a"
"""Digest of the sources that decide the converted rows, with the converter's version."""


def conversion_digest() -> str:
    """Digest ``converter.py`` and ``uid.py`` together with ``HiveHour.version``."""
    sources = {
        "converter.py": Path(converter.__file__),
        "uid.py": Path(bb_metrics.uid.__file__),
    }
    payload = {
        "files": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in sources.items()
        },
        "version": converter.HiveHour.version,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def test_the_conversion_sources_match_the_pinned_digest():
    assert conversion_digest() == CONVERSION_PIN, (
        "converter.py or uid.py changed, or HiveHour.version did. If the converted "
        "rows change, bump HiveHour.version. Then set CONVERSION_PIN to "
        f"{conversion_digest()}."
    )
