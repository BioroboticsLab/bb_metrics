# Copyright (c) 2026 jacobdavidson
# SPDX-License-Identifier: MIT
"""Convert one hive-hour of paired BeesBook camera files onto a recording axis.

Each entry is the hour a ``Cam_0`` file covers, with its ``Cam_1`` file as a
companion. Rows keep their UTC timestamp, camera and barcode. ``id`` is the
biological UID resolved from the hive, barcode and tag introductions, ``X`` and
``Y`` are the calibrated hive coordinates in centimeters, ``time`` is seconds
since the declared recording origin and ``frame`` is microseconds since it, the
resolution of the source timestamps, so the hours of one hive number one axis
and two unsynchronized cameras never share a frame by rounding. Rows outside
the file's own hour are dropped, which matches what BB Metrics computes from the
same file. Two rows of one UID at one timestamp are ambiguous, since file order
would pick which is the predecessor of the next row, and both are dropped.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from mosaic.core.track_converter import EntryHints, TrackConverter, TrackConvertParams

PAIR = re.compile(
    r"Cam_(\d)_(\d{4}-\d\d-\d\dT\d\d_\d\d_\d\dZ)--(\d{4}-\d\d-\d\dT\d\d_\d\d_\d\dZ)"
)


def file_bounds(path: Path) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the UTC hour that a trajectory file name declares."""
    match = PAIR.search(path.stem)
    if match is None:
        raise ValueError(f"not a BeesBook trajectory file name: {path.name}")
    return tuple(
        pd.Timestamp(f"{t[:11]}{t[11:].replace('_', ':')}") for t in match.groups()[1:]
    )


def resolve_uid(
    rows: pd.DataFrame, tags_csv: Path, hive: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return the UID of each row and whether a tag introduction resolved it."""
    from bb_metrics.uid import assign_uid, build_reuse_intervals

    dftags = pd.read_csv(tags_csv)
    dftags = dftags[~dftags["tag_start"].isna()]
    lookup = pd.DataFrame(
        {
            "hive": hive,
            "bee_id": rows["bee_id"].to_numpy(),
            "day": rows["timestamp"].to_numpy(),
        }
    )
    uid = assign_uid(lookup, dftags, date_col="day").to_numpy(dtype="int64")
    known = build_reuse_intervals(dftags)
    known = known[known["hive"] == hive]
    resolved = np.isin(rows["bee_id"].to_numpy(), known["bee_id"].to_numpy())
    return uid, resolved


class HiveHourParams(TrackConvertParams):
    """Where the recording axis starts and how identities resolve.

    Attributes:
        origin: The instant the recording axis starts at, as an ISO 8601 UTC
            timestamp. Required: a blank origin is refused when a file converts.
        tags_csv: The tag introduction table that resolves barcodes to UIDs.
        hive: The hive whose introductions apply.
    """

    origin: str = ""
    tags_csv: str = ""
    hive: str = "A"


class HiveHour(TrackConverter[HiveHourParams]):
    """Join both comb sides of one hive-hour on a UTC recording axis in centimeters."""

    src_format = "bb_metrics__hive_hour"
    version = "0.2"
    output_schema = "mosaic_cm_v1"
    carries_tracklets = True
    Params = HiveHourParams

    def companion_files(self, path: Path) -> tuple[Path, ...]:
        return (path.with_name(path.name.replace("Cam_0_", "Cam_1_", 1)),)

    def convert(
        self, path: Path, params: HiveHourParams, hints: EntryHints
    ) -> pd.DataFrame:
        if not params.origin.strip():
            raise ValueError(
                "HiveHourParams.origin is blank. Set origin to the instant that "
                "the recording axis starts at, such as '2030-01-01T00:00:00Z'."
            )
        start, end = file_bounds(path)
        parts = [path, *self.companion_files(path)]
        rows = pd.concat(
            [pd.read_parquet(p) for p in parts if p.exists()], ignore_index=True
        )
        utc = pd.to_datetime(rows["timestamp"], utc=True).astype("datetime64[ns, UTC]")
        rows["timestamp"] = utc
        rows = rows[(utc >= start) & (utc < end)].copy()
        rows = rows.sort_values(["timestamp", "cam_id", "bee_id"], kind="stable")
        origin = pd.Timestamp(params.origin)
        offset_ns = (
            (rows["timestamp"] - origin)
            .dt.total_seconds()
            .mul(1e9)
            .round()
            .astype("int64")
        )
        uid, resolved = resolve_uid(rows, Path(params.tags_csv), params.hive)
        ambiguous = (
            pd.DataFrame({"t": offset_ns.to_numpy(), "u": uid})
            .duplicated(keep=False)
            .to_numpy()
        )
        if ambiguous.any():
            print(
                f"[bb_metrics] {hints.sequence}: dropped {int(ambiguous.sum())} rows sharing a "
                "timestamp with another row of the same UID",
                flush=True,
            )
        keep = ~ambiguous
        rows, offset_ns, uid, resolved = (
            rows[keep],
            offset_ns[keep],
            uid[keep],
            resolved[keep],
        )
        out = pd.DataFrame(
            {
                "frame": (offset_ns // 1_000).to_numpy(),
                "time": offset_ns.to_numpy() / 1e9,
                "id": uid,
                "X": rows["x_hive"].to_numpy(dtype="float64"),
                "Y": rows["y_hive"].to_numpy(dtype="float64"),
                "group": hints.group or "",
                "sequence": hints.sequence or path.stem,
                "bee_id": rows["bee_id"].to_numpy(dtype="int64"),
                "cam_id": rows["cam_id"].to_numpy(dtype="int64"),
                "uid_resolved": resolved.astype("int8"),
                "timestamp_ns": rows["timestamp"].astype("int64").to_numpy(),
            }
        )
        return out.reset_index(drop=True)
