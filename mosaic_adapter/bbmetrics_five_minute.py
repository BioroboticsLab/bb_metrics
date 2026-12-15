# Copyright (c) 2026 jacobdavidson
# SPDX-License-Identifier: MIT
"""Compute BB Metrics' per-bee five-minute measurements for one hive-hour entry.

Runs the pinned BB Metrics package (``metricsfunctions.datafile_to_metrics``)
on the entry's staged camera files with an explicit period and eligibility
gate, and reads its product back through ``tables.load_metrics``. Each row is
one (UID, bin) that passed the package's gate. ``time`` is the bin start in
seconds since the recording origin, ``frame`` the bin's sample index (bins of
``period`` since the origin), and ``bin_start``/``bin_end`` the bin in seconds,
so the rows of every hour lie on one recording-wide axis.
"""

from pathlib import Path
from tempfile import mkdtemp

import bb_metrics
import numpy as np
import pandas as pd
from bb_metrics import metricsfunctions, tables
from bb_metrics.mosaic import adapter, fingerprint
from mosaic.core.params import Params
from mosaic.core.pipeline.column_contract import Column, Provides
from mosaic.core.pipeline.types import Inputs, Result, TrackInput
from pydantic import Field

PACKAGE_COLUMNS = [
    "hive",
    "bee_id",
    "uid",
    "timestamp_start",
    "timestamp_end",
    "num_detections",
    "dispersion",
    "speed_median",
    "speed_iqr",
    "num_trips",
    "fraction_squares_visited",
    "exit_distance_median",
    "frame_0_hist",
    "frame_1_hist",
    "frame_2_hist",
    "frame_3_hist",
    "frame_0_centermedian",
    "frame_1_centermedian",
    "frame_2_centermedian",
    "frame_3_centermedian",
    "inplace_events",
    "burst_events",
    "large_turn_events",
    "exit_edge_dist_first",
    "exit_edge_dist_last",
    "exit_edge_dist_min",
    "t_first_s",
    "t_last_s",
    "cam_first",
    "cam_last",
    "numbees0",
    "numbees1",
    "numbees2",
    "combhist_empty_cell",
    "combhist_open_brood",
    "combhist_capped_honey",
    "combhist_capped_brood",
    "combhist_other_cell",
    "combhist_off_comb",
]
KEY_COLUMNS = [
    "id",
    "group",
    "sequence",
    "time",
    "frame",
    "bin_start",
    "bin_end",
    "tracks_count",
]


class BBMetricsFiveMinute:
    name = "bbmetrics-five-minute"
    version = "0.1"
    category = "per-sequence"
    parallelizable = True
    scope_dependent = False
    accepts_overlap = False
    emits = "individual"
    follows_ids = True
    consumed_roots = ()
    relates = "none"
    track_spaces = frozenset({"plane_cm"})
    requires = (Column("id"), Column("sequence"), Column("group"), Column("time"))
    provides = Provides(adds=tuple(Column(c) for c in KEY_COLUMNS + PACKAGE_COLUMNS))

    class Inputs(Inputs[TrackInput | Result]):
        pass

    class Params(Params):
        stage_root: str = ""
        origin: str = ""
        hive: str = "A"
        files: dict[str, str] = Field(default_factory=dict)
        output: str = ""
        period: str = "5min"
        min_track_seconds: float = 5.0
        min_num_detections: int | None = None
        density: bool = True
        source_manifest_sha256: str = ""
        package_tree_sha256: str = ""
        adapter_sha256: str = ""

    def __init__(self, inputs=None, params=None):
        self.inputs = self.Inputs(("tracks",)) if inputs is None else inputs
        self.params = self.Params.from_overrides(params)

    def load_state(self, run_root, artifact_paths, dependency_lookups):
        return True

    def fit(self, inputs):
        pass

    def save_state(self, run_root):
        pass

    def apply(self, df):
        p = self.params
        if not p.origin.strip():
            raise ValueError(
                "Params.origin is blank. Set origin to the instant that the "
                "recording axis starts at, such as '2030-01-01T00:00:00Z'."
            )
        group, sequence = df[["group", "sequence"]].iloc[0]
        package_path, digest = fingerprint.package_fingerprint()
        if p.package_tree_sha256 and digest != p.package_tree_sha256:
            raise ValueError(
                f"Imported BB Metrics at {package_path} has fingerprint {digest}, "
                f"but the recipe records {p.package_tree_sha256}"
            )
        adapter_path, adapter_digest = fingerprint.adapter_fingerprint()
        if p.adapter_sha256 and adapter_digest != p.adapter_sha256:
            raise ValueError(
                f"Imported bb_metrics.mosaic at {adapter_path} has fingerprint "
                f"{adapter_digest}, but the recipe records {p.adapter_sha256}"
            )
        cam0 = Path(p.files[sequence])
        start, end = adapter.hour_of(cam0)
        files = adapter.hour_files(cam0)
        root = Path(p.stage_root)
        product_root = Path(p.output)
        product_root.mkdir(parents=True, exist_ok=True)
        out = Path(mkdtemp(prefix="compute-", dir=product_root))
        if p.density:
            (out / "alldetections").mkdir()
            for hour in pd.date_range(
                start.floor("h"), end, freq="h", inclusive="left"
            ):
                token = hour.strftime("%Y-%m-%d %H_%M_%S+00_00")
                name = f"hive_{p.hive}_ts_{token}_dt_60s.pklz"
                source = root / "metrics/alldetections" / name
                if source.exists():
                    (out / "alldetections" / name).symlink_to(source)
        cfg = adapter.configuration(root, out, start, end)
        bb_metrics.set_config(cfg)
        status = metricsfunctions.datafile_to_metrics(
            p.hive,
            start,
            end,
            files,
            True,
            p.period,
            p.min_num_detections,
            p.min_track_seconds,
            False,
            out,
            grid_lookup=adapter.grid_lookup(cfg),
        )
        if status == "empty":
            rows = pd.DataFrame(columns=PACKAGE_COLUMNS)
        elif status != "written":
            raise RuntimeError(f"BB Metrics failed {sequence}: {status}")
        else:
            rows = tables.load_metrics(
                p.period, cfg, start, end, hives=[p.hive], use_combined=False
            )
        period_s = pd.Timedelta(p.period).total_seconds()
        origin = pd.Timestamp(p.origin)
        offset = (
            pd.to_datetime(rows["timestamp_start"], utc=True) - origin
        ).dt.total_seconds()
        sample = np.round(offset.to_numpy(dtype="float64") / period_s).astype("int64")
        # Raw detections of the bee in the bin, from the converted tracks, beside
        # the package's own count.
        bins = np.floor(df["time"].to_numpy() / period_s).astype("int64")
        counts = (
            pd.Series(
                1, index=pd.MultiIndex.from_arrays([df["bee_id"].to_numpy(), bins])
            )
            .groupby(level=[0, 1])
            .sum()
        )
        tracked = counts.reindex(
            pd.MultiIndex.from_arrays([rows["bee_id"].to_numpy(dtype="int64"), sample])
        ).to_numpy()
        keyed = pd.DataFrame(
            {
                "id": rows["uid"].to_numpy(dtype="int64"),
                "group": group,
                "sequence": sequence,
                "time": sample * period_s,
                "frame": sample,
                "bin_start": sample * period_s,
                "bin_end": (sample + 1) * period_s,
                "tracks_count": tracked,
            }
        )
        rows = rows.reset_index(drop=True)
        for column in PACKAGE_COLUMNS:
            if column not in rows:
                rows[column] = np.nan
        return pd.concat([keyed, rows[PACKAGE_COLUMNS]], axis=1)
