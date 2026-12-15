# Copyright (c) 2026 jacobdavidson
# SPDX-License-Identifier: MIT
"""Stage a read-only window of a season's trajectories, and cut a stage into shorter files.

``stage_window`` mirrors the share's layout under ``--out`` so that a BB Metrics
config pointed at it finds every input, and ``SOURCE-SHA256SUMS`` names each
file with its digest. Files are copied, not linked, and made read-only. A
camera or all-detections file absent from the share is skipped and listed in
``SOURCE-MISSING``; the assets must all exist. Copying stops when the target's
file system would fall below ``--min-free-gb``. Every season-specific value
(share, config name, tag log, hive, window) is an argument.

``repartition`` writes a stage whose camera files cover shorter intervals than
the source stage's.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import shutil
import sys
from pathlib import Path

import pandas as pd

from .converter import file_bounds

CALIBRATION = [
    "saved_output/calibration/df_cornerpoints.csv",
    "saved_output/calibration/df_px_per_cm.csv",
]
GRID_TABLE = "comb_background/annotation_grids/annotation_grids_ds_8.parquet"
ALLDETECTIONS_DIR = "metrics/alldetections"
_SOURCE_SUMS = "SOURCE-SHA256SUMS"


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of the file at *path*."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_sums_path(root: Path) -> Path:
    """Return the checksum manifest of the stage at *root*."""
    return root / _SOURCE_SUMS


def _write_sums(root: Path, entries: list[tuple[str, str]]) -> None:
    """Write the manifest of the stage at *root* from ``(digest, name)`` pairs."""
    lines = [f"{digest}  {name}" for digest, name in entries]
    source_sums_path(root).write_text("\n".join(lines) + "\n")


def read_source_sums(root: Path) -> list[tuple[str, str]]:
    """Read the manifest of the stage at *root* as ``(digest, name)`` pairs.

    Raises:
        FileNotFoundError: The stage has no manifest.
    """
    pairs = (
        line.split(maxsplit=1)
        for line in source_sums_path(root).read_text().splitlines()
    )
    return [(digest, name) for digest, name in pairs]


def write_source_sums(root: Path) -> None:
    """Write the manifest for every file under *root*, sorted by path."""
    _write_sums(
        root,
        [
            (sha256_file(path), str(path.relative_to(root)))
            for path in sorted(root.rglob("*"))
            if path.is_file() and path.name != _SOURCE_SUMS
        ],
    )


def _assets(config_name: str, tag_log: str) -> list[str]:
    """Return the share-relative names of the assets every stage needs."""
    return [
        config_name,
        *CALIBRATION,
        "saved_output/tags/dftags.csv",
        f"saved_output/tags/{tag_log}",
        GRID_TABLE,
    ]


def _hours(start: str, end: str) -> list[pd.Timestamp]:
    """Return the UTC hours that start in ``[start, end)``."""
    return list(pd.date_range(start, end, freq="h", inclusive="left", tz="UTC"))


def camera_file_name(cam: int | str, start: pd.Timestamp, end: pd.Timestamp) -> str:
    """Return the name of camera *cam*'s file for the UTC interval ``[start, end)``."""
    return f"Cam_{cam}_{start:%Y-%m-%dT%H_%M_%SZ}--{end:%Y-%m-%dT%H_%M_%SZ}.parquet"


def alldetections_file_name(hive: str, hour: pd.Timestamp) -> str:
    """Return the name of the all-detections file of *hive* for the UTC *hour*."""
    return f"hive_{hive}_ts_{hour:%Y-%m-%d %H_%M_%S}+00_00_dt_60s.pklz"


def link_alldetections(
    stage: Path, folder: Path, hive: str, start: pd.Timestamp, end: pd.Timestamp
) -> None:
    """Link the stage's all-detections files of the hours of ``[start, end)``.

    Args:
        stage: The staged root.
        folder: The folder to create and fill with links.
        hive: The hive whose files are linked.
        start: The start of the interval, which the first hour floors to.
        end: The end of the interval, exclusive.
    """
    folder.mkdir()
    for hour in pd.date_range(start.floor("h"), end, freq="h", inclusive="left"):
        name = alldetections_file_name(hive, hour)
        source = stage / ALLDETECTIONS_DIR / name
        if source.exists():
            (folder / name).symlink_to(source)


def stage_window(
    share: Path,
    out: Path,
    start: str,
    end: str,
    config_name: str,
    tag_log: str,
    hive: str = "A",
    min_free_gb: float = 30.0,
) -> None:
    """Copy a read-only window of a season's share to *out*, with a checksum manifest.

    Args:
        share: The season's share root.
        out: The staged root to write.
        start: First hour of the window, read as UTC.
        end: End of the window, read as UTC and exclusive.
        config_name: File name of the season config at the share root.
        tag_log: File name of the tag log in ``saved_output/tags`` of the share.
        hive: The hive whose all-detections files are staged.
        min_free_gb: Stop before a copy that would leave less than this free at
            *out*.

    Raises:
        ValueError: A copy's digest differs from its source's.
        OSError: The next copy would leave less than *min_free_gb* free
            (``errno.ENOSPC``).
    """
    names = _assets(config_name, tag_log)
    grids = pd.read_parquet(share / GRID_TABLE)
    names += [
        f"comb_background/annotation_grids/{Path(p).name}" for p in grids["grid_path"]
    ]
    optional = []
    for hour in _hours(start, end):
        nxt = hour + pd.Timedelta(hours=1)
        for cam in (0, 1):
            optional.append(f"trajectory_data/{camera_file_name(cam, hour, nxt)}")
        optional.append(f"{ALLDETECTIONS_DIR}/{alldetections_file_name(hive, hour)}")
    missing = [name for name in optional if not (share / name).exists()]
    names += [name for name in optional if name not in missing]
    out.mkdir(parents=True, exist_ok=True)
    entries: list[tuple[str, str]] = []
    for name in names:
        source = share / name
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            free = shutil.disk_usage(out).free - source.stat().st_size
            if free < min_free_gb * 1e9:
                raise OSError(
                    errno.ENOSPC,
                    f"stopped before {name}: {free / 1e9:.1f} GB would remain free",
                )
            shutil.copyfile(source, target)
            target.chmod(0o444)
        digest = sha256_file(target)
        if digest != sha256_file(source):
            raise ValueError(f"copy differs from source: {name}")
        entries.append((digest, name))
        print(name, flush=True)
    _write_sums(out, entries)
    (out / "SOURCE-MISSING").write_text("".join(f"{name}\n" for name in missing))
    print(
        f"staged {len(entries)} files from {share}, {len(missing)} absent", flush=True
    )


def repartition(source: Path, out: Path, minutes: int = 30) -> None:
    """Write a stage whose camera files cover *minutes* instead of an hour.

    Every observation of the source stage is kept, and each file is cut at the
    multiples of *minutes* into ``Cam_<c>_<start>--<end>.parquet``. Assets other
    than trajectories are copied. A camera absent for an interval in the source
    is absent in every piece of it.

    Args:
        source: The staged root to read.
        out: The staged root to write.
        minutes: The length of each piece.
    """
    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        rel = path.relative_to(source)
        if rel.parts[0] == "trajectory_data" or rel.name == _SOURCE_SUMS:
            continue
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out / rel)
    (out / "trajectory_data").mkdir(parents=True, exist_ok=True)
    step = pd.Timedelta(minutes=minutes)
    for path in sorted((source / "trajectory_data").glob("Cam_*.parquet")):
        start, end = file_bounds(path)
        cam = path.name[4]
        rows = pd.read_parquet(path)
        utc = pd.to_datetime(rows["timestamp"], utc=True)
        for piece in pd.date_range(start, end, freq=step, inclusive="left"):
            part = rows[(utc >= piece) & (utc < piece + step)]
            name = camera_file_name(cam, piece, piece + step)
            part.to_parquet(out / "trajectory_data" / name, index=False)
    write_source_sums(out)
    print(
        f"wrote {len(list((out / 'trajectory_data').glob('*.parquet')))} trajectory files"
    )


def main(argv: list[str] | None = None) -> None:
    """Run the command line: stage a window of a season's share."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--share", type=Path, required=True, help="the season's share root"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="the staged root to write"
    )
    parser.add_argument("--start", required=True, help="first hour of the window, UTC")
    parser.add_argument(
        "--end", required=True, help="end of the window, UTC, exclusive"
    )
    parser.add_argument(
        "--config-name", required=True, help="season config file at the share root"
    )
    parser.add_argument(
        "--tag-log", required=True, help="tag log file in saved_output/tags"
    )
    parser.add_argument("--hive", default="A")
    parser.add_argument("--min-free-gb", type=float, default=30.0)
    args = parser.parse_args(argv)
    try:
        stage_window(
            args.share,
            args.out,
            args.start,
            args.end,
            args.config_name,
            args.tag_log,
            hive=args.hive,
            min_free_gb=args.min_free_gb,
        )
    except OSError as error:
        if error.errno != errno.ENOSPC:
            raise
        sys.exit(error.strerror)


if __name__ == "__main__":
    main()
