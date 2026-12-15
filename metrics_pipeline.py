"""
Helpers for step 2 (calculate metrics): pairing trajectory files, running metrics,
and computing feeder/exit visit tables.
"""

import glob
import json
import multiprocessing
import os
import subprocess
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import get_config
from . import datafunctions as dfunc
from . import metricsfunctions as mfunc
from .uid import assign_uid, build_reuse_intervals


def build_pairs_from_traj(all_datafiles: Iterable[Path], cam_hive_map: dict) -> Tuple[list, list]:
    """
    Group trajectory parquet files into pairs per hive/start/end based on filename.
    Returns (pairs, unmatched).
    Each pair entry: (hive, startdt, enddt, [file_cam_left, file_cam_right])
    """
    from bb_binary.parsing import parse_video_fname

    buckets = defaultdict(list)
    for fp in all_datafiles:
        base = Path(fp).name
        cam, startdt, enddt = parse_video_fname(base)
        hive = cam_hive_map[cam]
        buckets[(hive, startdt, enddt)].append((cam, fp))

    pairs, unmatched = [], []
    for (hive, startdt, enddt), items in buckets.items():
        items_sorted = sorted(items, key=lambda x: x[0])
        if len(items_sorted) >= 2:
            pairs.append((hive, startdt, enddt, [items_sorted[0][1], items_sorted[1][1]]))
            if len(items_sorted) > 2:
                unmatched.append((hive, startdt, enddt, [p for _, p in items_sorted[2:]]))
        else:
            unmatched.append((hive, startdt, enddt, [p for _, p in items_sorted]))
    return pairs, unmatched


def default_min_track_seconds(time_division: str) -> float:
    """Default tracked-time gate per time division (90/30/12 detections at 6 fps)."""
    if time_division == "60min":
        return 15.0
    if time_division == "5min":
        return 5.0
    return 2.0  # "1min" and any finer/other division


def run_metrics_from_pairs(
    pairs: List[tuple],
    *,
    reprocess: bool = False,
    update: bool = True,
    time_division: str = "1min",
    min_num_detections: Optional[int] = None,
    min_track_seconds: Optional[float] = None,
    save_xy_hist: bool = True,
    metrics_dir: Optional[Path] = None,
    num_processes: int = 6,
    grid_lookup=None,
    comb_label_order=None,
):
    """
    Dispatch metric computation across pairs using mfunc.datafile_to_metrics.
    """
    cfg = get_config()
    if metrics_dir is None:
        metrics_dir = getattr(cfg, "metrics_dir", None)
    if metrics_dir is None:
        raise ValueError("metrics_dir not set (pass metrics_dir or set cfg.metrics_dir)")

    # combhist looks up analysis-frame trajectory coordinates in the comb grids.
    if grid_lookup is not None:
        grid_lookup.check_frame("analysis")

    # Minimum tracked time required to compute metrics for a (bee, time-segment).
    # Expressed in SECONDS and converted to a detection count per file using the
    # fps inferred from that file's timestamps (in datafile_to_metrics), so the
    # filter is consistent across sampling rates (3 fps, 6 fps, 14-fps bursts).
    # These defaults reproduce the historical counts (90/30/12) exactly at 6 fps.
    # `min_num_detections`, if given, is an explicit count override (fps-independent).
    if min_num_detections is None and min_track_seconds is None:
        min_track_seconds = default_min_track_seconds(time_division)

    args = [
        (
            hive,
            start,
            end,
            datafiles,
            reprocess,
            time_division,
            min_num_detections,
            min_track_seconds,
            save_xy_hist,
            str(metrics_dir),
            update,
            grid_lookup,
            comb_label_order,
        )
        for hive, start, end, datafiles in pairs
    ]

    with multiprocessing.Pool(processes=num_processes) as pool:
        pool.starmap(mfunc.datafile_to_metrics, args)


# ---------------------------------------------------------------------------
# Cluster runs: the same per-pair work as run_metrics_from_pairs, as a batch job.
#
# A run lives in a run directory, by default <metrics_dir>/_cluster/<td>-<stamp>/:
#   RUN.json        run parameters, read back by every worker (python -m bb_metrics.run_metrics)
#   pairs.jsonl     the pairs submitted (one {hive, start, end, datafiles} per line)
#   status/*.jsonl  one line per processed pair, written by the workers
# The submission itself (chunking, Indexed Job, kubectl) is done by bb_hpc
# (running_k8s/metrics_submit.py), which reads RUN.json and pairs.jsonl.
# ---------------------------------------------------------------------------

def _pair_to_json(pair) -> dict:
    hive, start, end, datafiles = pair
    return {
        "hive": hive,
        "start": pd.Timestamp(start).isoformat(),
        "end": pd.Timestamp(end).isoformat(),
        "datafiles": [str(f) for f in datafiles],
    }


def write_pairs_file(pairs: List[tuple], path: Path) -> Path:
    """Write pairs as JSONL (timestamps as ISO strings)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for pair in pairs:
            f.write(json.dumps(_pair_to_json(pair)) + "\n")
    return path


def read_pairs_file(path: Path) -> List[tuple]:
    """Read a pairs JSONL file back into (hive, start, end, datafiles) tuples."""
    pairs = []
    with open(path) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                pairs.append((d["hive"], pd.Timestamp(d["start"]), pd.Timestamp(d["end"]), d["datafiles"]))
    return pairs


def bb_metrics_commit() -> str:
    """Git commit of the bb_metrics code in use ('unknown' if not a git checkout)."""
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        dirty = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True,
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def read_status(run_dirs: Iterable[Path]) -> pd.DataFrame:
    """Per-pair worker status lines from one or more run directories (latest line per output wins)."""
    rows = []
    for run_dir in run_dirs:
        for sf in sorted(Path(run_dir).glob("status/*.jsonl")):
            with open(sf) as f:
                rows.extend(json.loads(line) for line in f if line.strip())
    if not rows:
        return pd.DataFrame(columns=["output", "status", "seconds", "finished", "bb_metrics_commit"])
    df = pd.DataFrame(rows).sort_values("finished")
    return df.drop_duplicates("output", keep="last").reset_index(drop=True)


def _cluster_run_dirs(metrics_dir: Path, time_division: str) -> List[Path]:
    return sorted((Path(metrics_dir) / "_cluster").glob(f"{time_division}-*"))


def pending_pairs(
    pairs: List[tuple],
    time_division: str,
    metrics_dir: Path,
    *,
    reprocess: bool = False,
    update: bool = True,
) -> List[tuple]:
    """Pairs that still need computing: output missing, or older than its sources (when update).

    Hours an earlier cluster run found empty (no output written by design) are not resubmitted
    unless reprocess. Uses the same skip rule as datafile_to_metrics.
    """
    if reprocess:
        return list(pairs)
    empty = set()
    st = read_status(_cluster_run_dirs(metrics_dir, time_division))
    if len(st):
        empty = set(st.loc[st["status"] == "empty", "output"])
    out = []
    for pair in pairs:
        hive, _, _, datafiles = pair
        mf = mfunc.metrics_file_for(hive, datafiles, time_division, metrics_dir)
        if mf.exists():
            if not update:
                continue
            if max(os.path.getmtime(d) for d in datafiles) <= mf.stat().st_mtime:
                continue
        elif str(mf) in empty:
            continue
        out.append(pair)
    return out


def prepare_metrics_run(
    cfg_path,
    time_division: str,
    *,
    metrics_dir: Optional[Path] = None,
    min_track_seconds: Optional[float] = None,
    min_num_detections: Optional[float] = None,
    grid_parquet: Optional[Path] = None,
    save_xy_hist: bool = False,
    reprocess: bool = False,
    update: bool = True,
    pairs: Optional[List[tuple]] = None,
) -> Optional[Path]:
    """Write a run directory (RUN.json + pairs.jsonl) for the pending pairs; None if nothing is pending.

    Builds the pairs from cfg.traj_outdir unless `pairs` is given. The gate works as in
    run_metrics_from_pairs: min_track_seconds defaults by time division, and an explicit
    min_num_detections is a raw count that overrides it. `grid_parquet`
    (annotation_grids_ds_<ds>.parquet) enables the comb histograms.
    """
    import bb_metrics
    from datetime import datetime, timezone

    cfg_path = Path(cfg_path).resolve()
    cfg = bb_metrics.load_config(cfg_path)
    metrics_dir = Path(metrics_dir or cfg.metrics_dir)
    if min_num_detections is None and min_track_seconds is None:
        min_track_seconds = default_min_track_seconds(time_division)

    if pairs is None:
        pairs, unmatched = build_pairs_from_traj(sorted(Path(cfg.traj_outdir).glob("*.parquet")), cfg.cam_hive_map)
        if unmatched:
            print(f"{len(unmatched)} unmatched trajectory files/groups (not submitted)")
    todo = pending_pairs(pairs, time_division, metrics_dir, reprocess=reprocess, update=update)
    print(f"pairs: {len(pairs)}, pending: {len(todo)}")
    if not todo:
        return None

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = metrics_dir / "_cluster" / f"{time_division}-{stamp}"
    (run_dir / "status").mkdir(parents=True, exist_ok=True)
    write_pairs_file(todo, run_dir / "pairs.jsonl")
    record = {
        "config_path": str(cfg_path),
        "metrics_dir": str(metrics_dir),
        "time_division": time_division,
        "min_track_seconds": min_track_seconds,
        "min_num_detections": min_num_detections,
        "grid_parquet": str(grid_parquet) if grid_parquet else None,
        "save_xy_hist": bool(save_xy_hist),
        "reprocess": bool(reprocess),
        "update": bool(update),
        "n_pairs": len(todo),
        "n_pairs_total": len(pairs),
        "created": datetime.now(timezone.utc).isoformat(),
        "submit_bb_metrics_commit": bb_metrics_commit(),
        "run_dir": str(run_dir),
    }
    (run_dir / "RUN.json").write_text(json.dumps(record, indent=2))
    return run_dir


def submit_metrics_cluster(
    cfg_path,
    time_division: str,
    *,
    bb_hpc_dir,
    dry_run: bool = False,
    workers: Optional[int] = None,
    chunk_size: Optional[int] = None,
    **run_kwargs,
) -> dict:
    """Submit metrics for all pending hive-hour pairs as one k8s Indexed Job (via bb_hpc).

    Writes the run directory with prepare_metrics_run (run_kwargs: metrics_dir, min_track_seconds,
    min_num_detections, grid_parquet, save_xy_hist, reprocess, update, pairs), then calls
    bb_hpc's running_k8s.metrics_submit, which chunks pairs.jsonl into an Indexed Job.
    Workers read every parameter from RUN.json, so the record is what ran.
    Returns the run record (dict, with the k8s job name); check progress with check_metrics_complete.
    """
    import sys

    run_dir = prepare_metrics_run(cfg_path, time_division, **run_kwargs)
    if run_dir is None:
        return {}
    cmd = [sys.executable, "-m", "bb_hpc.running_k8s.metrics_submit", "--run-dir", str(run_dir)]
    if dry_run:
        cmd.append("--dry-run")
    if workers is not None:
        cmd += ["--workers", str(int(workers))]
    if chunk_size is not None:
        cmd += ["--chunk-size", str(int(chunk_size))]
    subprocess.run(cmd, cwd=str(Path(bb_hpc_dir).resolve().parent), check=True)

    # metrics_submit adds the k8s job name to RUN.json
    return json.loads((run_dir / "RUN.json").read_text())


def check_metrics_complete(
    pairs: List[tuple],
    time_division: str,
    metrics_dir: Path,
) -> pd.DataFrame:
    """One row per pair with its output state: ok, empty (hour had no bee passing the gate),
    error, or missing (not processed yet / pod died). Status comes from the cluster status logs;
    an existing output file always counts as ok.
    """
    st = read_status(_cluster_run_dirs(metrics_dir, time_division))
    st = st.set_index("output") if len(st) else st
    rows = []
    for hive, start, end, datafiles in pairs:
        mf = mfunc.metrics_file_for(hive, datafiles, time_division, metrics_dir)
        last = st.loc[str(mf)] if len(st) and str(mf) in st.index else None
        if mf.exists():
            state = "ok"
        elif last is None:
            state = "missing"
        elif last["status"] == "empty":
            state = "empty"
        elif str(last["status"]).startswith("error"):
            state = "error"
        else:
            state = "missing"
        rows.append({
            "hive": hive, "start": start, "end": end, "output": str(mf), "state": state,
            "status": None if last is None else last["status"],
            "bb_metrics_commit": None if last is None else last.get("bb_metrics_commit"),
        })
    df = pd.DataFrame(rows)
    if len(df):
        print(df["state"].value_counts().to_string())
    return df


def define_feeder_visits(df: pd.DataFrame, visit_gap_seconds: int = 15, confidence_threshold: float = 0.01) -> pd.DataFrame:
    """
    Build visit table from feeder/exit detections.
    """
    df_tagged = df[df["detection_type"] == "TaggedBee"].copy()
    df_tagged = df_tagged[df_tagged["bee_id_confidence"] > confidence_threshold]
    if len(df_tagged) == 0:
        return pd.DataFrame()

    df_tagged = df_tagged.sort_values(by=["bee_id", "timestamp"])
    df_tagged["time_diff"] = df_tagged.groupby("bee_id")["timestamp"].diff().fillna(pd.Timedelta(seconds=0))
    df_tagged["time_diff"] = df_tagged["time_diff"].dt.total_seconds()
    df_tagged["new_visit"] = (df_tagged["time_diff"] > visit_gap_seconds).astype(int)
    df_tagged["visit_id"] = df_tagged.groupby("bee_id")["new_visit"].cumsum()

    visit_df = (
        df_tagged.groupby(["bee_id", "visit_id"], as_index=False)
        .agg(
            start_time=("timestamp", "min"),
            end_time=("timestamp", "max"),
            detection_count=("timestamp", "count"),
            cam_id=("cam_id", lambda x: x.mode().iloc[0]),
        )
    )
    visit_df["duration_seconds"] = (visit_df["end_time"] - visit_df["start_time"]).dt.total_seconds()
    return visit_df


def pair_by_date(datadir: Path, pattern_c: str, pattern_nc: str = None) -> list:
    """Pair CLAHE (-c) and non-CLAHE (-nc) daily files by date.

    If pattern_nc is None (or matches no files) — e.g. 2026, where only CLAHE
    files are produced — each -c file is paired with itself. process_visit_pairs
    concats then drops duplicates, so a self-pair yields the single-file content.
    """
    files_c = sorted(datadir.glob(pattern_c))
    c_by_date = {p.stem.split("_", 1)[0]: p for p in files_c}

    files_nc = sorted(datadir.glob(pattern_nc)) if pattern_nc else []
    if not files_nc:
        return [[c_by_date[d], c_by_date[d]] for d in sorted(c_by_date.keys())]

    nc_by_date = {p.stem.split("_", 1)[0]: p for p in files_nc}
    return [[c_by_date[d], nc_by_date[d]] for d in sorted(c_by_date.keys() & nc_by_date.keys())]


def process_visit_pairs(
    file_pairs: Iterable[list],
    *,
    visit_gap_seconds: int = 15,
    confidence_threshold: float = 0.0,
) -> pd.DataFrame:
    visits = []
    for filec, filenc in file_pairs:
        df_combined = pd.concat((pd.read_parquet(filec), pd.read_parquet(filenc)))
        df_combined = df_combined.drop_duplicates(subset=["timestamp", "cam_id", "bee_id"], keep="first")
        visit_df = define_feeder_visits(df_combined, visit_gap_seconds=visit_gap_seconds, confidence_threshold=confidence_threshold)
        visits.append(visit_df)
    if not visits:
        return pd.DataFrame()
    return pd.concat(visits).reset_index(drop=True)


def load_visit_tables(metrics_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    metrics_dir = Path(metrics_dir)
    df_feedervisits = pd.read_parquet(metrics_dir / "df_feedervisits.parquet")
    df_exitvisits = pd.read_parquet(metrics_dir / "df_exitvisits.parquet")
    return df_feedervisits, df_exitvisits


def load_metrics_files(metrics_dir: Path, pattern: str = "metrics-60min*") -> pd.DataFrame:
    metrics_dir = Path(metrics_dir)
    files = sorted(metrics_dir.glob(pattern))
    if not files:
        return pd.DataFrame()
    return pd.concat((pd.read_parquet(f) for f in files)).reset_index(drop=True)


def build_day_data_matrix(
    df_metrics: pd.DataFrame,
    day_to_number: dict,
    *,
    dftags: Optional[pd.DataFrame] = None,
    tz: str = "Europe/Berlin",
    daysine_peaktime: Optional[float] = None,
    sumqs: Optional[List[str]] = None,
    weightedmeanqs: Optional[List[str]] = None,
) -> pd.DataFrame:
    if df_metrics.empty:
        return pd.DataFrame()

    if sumqs is None:
        sumqs = ["num_detections", "num_trips", "inplace_events", "burst_events", "large_turn_events"]

    df_metrics = df_metrics.copy()
    df_metrics["timestamp_start_cest"] = df_metrics["timestamp_start"].dt.tz_convert(tz)
    df_metrics["timestamp_end_cest"] = df_metrics["timestamp_end"].dt.tz_convert(tz)
    df_metrics["day"] = df_metrics["timestamp_start_cest"].dt.date
    df_metrics["daynum"] = df_metrics["day"].map(day_to_number)

    # Assign uid if tag introduction data is available
    has_uid = dftags is not None and not dftags.empty
    if has_uid:
        df_metrics["uid"] = assign_uid(df_metrics, dftags).values

    def weighted_mean(values, weights):
        values = np.asarray(values, dtype=float)
        weights = np.asarray(weights, dtype=float)
        ok = ~np.isnan(values) & ~np.isnan(weights)
        total_weight = weights[ok].sum()
        if total_weight == 0:
            return np.nan
        return (values[ok] * weights[ok]).sum() / total_weight

    df_metrics["Hour"] = df_metrics["timestamp_start_cest"].dt.hour + df_metrics["timestamp_start_cest"].dt.minute / 60.0
    if daysine_peaktime is None:
        df_metrics["daysinevals"] = np.sin(2 * np.pi * df_metrics["Hour"] / 24)
    else:
        # Peak of sine wave at daysine_peaktime in local hours.
        middle_offset = daysine_peaktime - 6.0
        df_metrics["daysinevals"] = np.sin((df_metrics["Hour"] - middle_offset) / 24 * (2 * np.pi))

    if weightedmeanqs is None:
        numeric_cols = df_metrics.select_dtypes(include=[np.number]).columns.tolist()
        exclude = set(sumqs + ["bee_id", "uid", "daynum", "Hour", "daysinevals"] + list(mfunc.GAP_BOUNDARY_COLS))
        weightedmeanqs = [col for col in numeric_cols if col not in exclude]

    group_keys = ["hive", "bee_id", "uid", "daynum", "day"] if has_uid else ["hive", "bee_id", "daynum", "day"]
    grouped = df_metrics.groupby(group_keys)

    results = []
    for name, group in grouped:
        if has_uid:
            hive, bee_id, uid, day_num, day = name
            result = {"hive": hive, "bee_id": bee_id, "uid": uid, "daynum": day_num, "day": day}
        else:
            hive, bee_id, day_num, day = name
            result = {"hive": hive, "bee_id": bee_id, "daynum": day_num, "day": day}

        for q in sumqs:
            result[q] = group[q].sum()

        for q in weightedmeanqs:
            result[q] = weighted_mean(group[q], group["num_detections"])

        speed_median = group["speed_median"]
        daysinevals = group["daysinevals"]
        weights = group["num_detections"]
        numerator = np.nansum(speed_median * daysinevals * weights)
        denominator = np.nansum(speed_median * weights)
        result["speed_circadian_coeff"] = numerator / denominator if denominator != 0 else np.nan

        results.append(result)

    out_cols = group_keys + sumqs + weightedmeanqs + ["speed_circadian_coeff"]
    return pd.DataFrame(results, columns=out_cols)


def _build_daily_visit_summary(
    df_visits: pd.DataFrame,
    day_to_number: dict,
    visit_label: str,
    dftags: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    if df_visits.empty:
        return pd.DataFrame(columns=["hive", "bee_id", "daynum", "day"])

    df_visits = df_visits.copy()
    df_visits["day"] = df_visits["start_time"].dt.date
    df_visits["daynum"] = df_visits["day"].map(day_to_number)
    df_visits = df_visits[df_visits["daynum"] >= 0]
    df_visits["hive"] = df_visits["cam_id"].apply(lambda x: x[-1])

    has_uid = dftags is not None and not dftags.empty
    if has_uid:
        df_visits["uid"] = assign_uid(df_visits, dftags).values

    group_keys = ["hive", "bee_id", "uid", "daynum", "day"] if has_uid else ["hive", "bee_id", "daynum", "day"]

    return (
        df_visits.groupby(group_keys, as_index=False)
        .agg(
            **{
                f"num_{visit_label}_visits": ("visit_id", "count"),
                f"{visit_label}_visit_duration_mean": ("duration_seconds", "mean"),
            }
        )
    )


def merge_daily_visit_metrics(
    dfday: pd.DataFrame,
    df_feedervisits: pd.DataFrame,
    df_exitvisits: pd.DataFrame,
    day_to_number: dict,
    dftags: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    df_feeder_daily = _build_daily_visit_summary(df_feedervisits, day_to_number, "feeder", dftags=dftags)
    df_exit_daily = _build_daily_visit_summary(df_exitvisits, day_to_number, "exit", dftags=dftags)

    has_uid = "uid" in dfday.columns and "uid" in df_feeder_daily.columns
    merge_keys = ["hive", "bee_id", "uid", "daynum", "day"] if has_uid else ["hive", "bee_id", "daynum", "day"]

    dfday = pd.merge(dfday, df_feeder_daily, on=merge_keys, how="left")
    dfday["num_feeder_visits"] = dfday["num_feeder_visits"].fillna(0)
    dfday["feeder_visit_duration_mean"] = dfday["feeder_visit_duration_mean"].fillna(0)

    has_uid_exit = "uid" in dfday.columns and "uid" in df_exit_daily.columns
    merge_keys_exit = ["hive", "bee_id", "uid", "daynum", "day"] if has_uid_exit else ["hive", "bee_id", "daynum", "day"]

    dfday = pd.merge(dfday, df_exit_daily, on=merge_keys_exit, how="left")
    dfday["num_exit_visits"] = dfday["num_exit_visits"].fillna(0)
    dfday["exit_visit_duration_mean"] = dfday["exit_visit_duration_mean"].fillna(0)

    return dfday


def save_day_data_matrix(dfday: pd.DataFrame, metrics_dir: Path, filename: str = "daydatamat.csv") -> Path:
    metrics_dir = Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    output_path = metrics_dir / filename
    dfday.to_csv(output_path, index=False)
    return output_path


def build_day_xyhist(
    xyhist_dir: Path,
    *,
    output_hdf5_file: Optional[Path] = None,
    tz: str = "Europe/Berlin",
) -> Optional[Path]:
    import h5py
    import pytz

    xyhist_dir = Path(xyhist_dir)
    if output_hdf5_file is None:
        output_hdf5_file = xyhist_dir / "dayxyhist.h5"

    xyhist_files = sorted(xyhist_dir.glob("xyhist-*.h5"))
    if not xyhist_files:
        print(f"No xyhist files found under {xyhist_dir}")
        return None

    day_to_files = defaultdict(set)
    target_tz = pytz.timezone(tz)

    for filepath in xyhist_files:
        filename = filepath.name
        try:
            start_timestamp, end_timestamp = dfunc.parse_data_file_timestamps(filename)
            start_local = start_timestamp.astimezone(target_tz)
            end_local = end_timestamp.astimezone(target_tz)
            current_day = start_local.date()
            end_day = end_local.date()
            while current_day <= end_day:
                day_to_files[current_day].add(filepath)
                current_day += timedelta(days=1)
        except ValueError as exc:
            print(exc)
            continue

    with h5py.File(output_hdf5_file, "w") as output_hdf:
        for day in sorted(day_to_files.keys()):
            print(f"Processing day {day}")
            per_day_xyhist = {}
            files_for_day = day_to_files[day]
            for filepath in files_for_day:
                filename = filepath.name
                try:
                    hive_name = dfunc.parse_hive_name(filename)
                    with h5py.File(filepath, "r") as hdf_file:
                        for bee_id in hdf_file.keys():
                            bee_group = hdf_file[bee_id]
                            for day_str in bee_group.keys():
                                day_group = bee_group[day_str]
                                for hour_str in day_group.keys():
                                    hour_group = day_group[hour_str]
                                    xyhist = hour_group["xyhist"][:]
                                    timestamp_start_str = hour_group.attrs["timestamp_start"]
                                    timestamp_start = pd.to_datetime(timestamp_start_str)
                                    if timestamp_start.tzinfo is None:
                                        timestamp_start = timestamp_start.tz_localize("UTC")
                                    timestamp_start_local = timestamp_start.tz_convert(target_tz)
                                    data_day = timestamp_start_local.date()
                                    if data_day != day:
                                        continue
                                    key = (hive_name, bee_id)
                                    if key not in per_day_xyhist:
                                        per_day_xyhist[key] = xyhist.copy()
                                    else:
                                        per_day_xyhist[key] += xyhist
                except Exception as exc:
                    print(f"Error processing file {filepath}: {exc}")
                    continue

            for (hive_name, bee_id), xyhist in per_day_xyhist.items():
                hive_group = output_hdf.require_group(hive_name)
                bee_group = hive_group.require_group(str(bee_id))
                day_str = day.strftime("%Y%m%d")
                dataset_name = f"day_{day_str}"
                if dataset_name in bee_group:
                    del bee_group[dataset_name]
                bee_group.create_dataset(dataset_name, data=xyhist, compression="gzip", compression_opts=9)

    return output_hdf5_file


class LifetimeEstimator:
    def __init__(
        self,
        mu_days_alive: int = 21,
        sigma_days_alive: int = 25,
        min_detections: int = 1000,
        max_detections: int = 3000,
        dead_rate_beta: float = 25,
        *,
        num_tune: int = 1000,
        num_draws: int = 1000,
        target_accept: float = 0.9,
        cores: int = 4,
        chains: int = 4,
    ):
        self.mu_days_alive = mu_days_alive
        self.sigma_days_alive = sigma_days_alive
        self.min_detections = min_detections
        self.max_detections = max_detections
        self.dead_rate_beta = dead_rate_beta
        # Sampler settings (each overridable per-call in fit()). Defaults trade the
        # original chains=12/draws=5000 for ~5x faster sampling; on real bees the
        # posterior-mean death day matches the old settings within ~0.1 day. Raise
        # num_draws / chains for tighter posteriors at the cost of speed.
        self.num_tune = num_tune
        self.num_draws = num_draws
        self.target_accept = target_accept
        self.cores = cores
        self.chains = chains

    def fit(
        self,
        num_detect,
        *,
        switchpoint_emerged: int = 0,
        num_tune: Optional[int] = None,
        num_draws: Optional[int] = None,
        target_accept: Optional[float] = None,
        progress: bool = False,
        cores: Optional[int] = None,
        chains: Optional[int] = None,
    ):
        import pymc as pm
        import scipy.stats

        # Fall back to the instance defaults set in __init__ when not overridden.
        num_tune = self.num_tune if num_tune is None else num_tune
        num_draws = self.num_draws if num_draws is None else num_draws
        target_accept = self.target_accept if target_accept is None else target_accept
        cores = self.cores if cores is None else cores
        chains = self.chains if chains is None else chains

        num_detections = num_detect.copy()
        num_detections -= self.min_detections
        num_detections = np.clip(num_detections, 0, self.max_detections)
        num_detections = num_detections / self.max_detections

        observed_data = (num_detections > 0.5).astype(int)
        days = np.arange(num_detections.shape[0]).astype(np.float64)

        model = pm.Model()
        with model:
            p_days_alive = scipy.stats.norm.pdf(np.arange(len(days)), self.mu_days_alive, self.sigma_days_alive)
            p_days_alive /= p_days_alive.sum()

            days_alive = pm.Categorical("days_alive", p=p_days_alive)
            switchpoint_died = pm.Deterministic("switchpoint_died", switchpoint_emerged + days_alive)

            threshold = pm.Beta("dead_rate", alpha=1, beta=self.dead_rate_beta)
            probability_higher = pm.Beta("probability_higher", alpha=5, beta=1)
            probability_lower = pm.Beta("probability_lower", alpha=1, beta=5)

            rate = pm.math.switch(
                (days >= switchpoint_emerged) & (days <= switchpoint_died),
                probability_higher,
                probability_lower,
            )

            pm.Bernoulli("detections", rate, observed=observed_data)

            trace = pm.sample(
                tune=num_tune,
                draws=num_draws,
                progressbar=progress,
                target_accept=target_accept,
                cores=cores,
                chains=chains,
            )

        return model, trace, num_detections


class BirthEstimator:
    """Bayesian changepoint estimator for a bee's emergence (birth) day.

    Mirror of :class:`LifetimeEstimator` for the *rising* edge: it finds the day a
    bee's daily detections switch from low to high (emergence) rather than high to
    low (death). It is meant to run on an EARLY WINDOW of each bee's series (the
    first ``birth_window`` days) so a later death-drop cannot bias the rise — see
    :func:`estimate_birth_days`. The detection preprocessing and sampler settings
    match LifetimeEstimator; only the prior and the single-changepoint rate differ.
    """

    def __init__(
        self,
        mu_emergence: int = 0,
        sigma_emergence: int = 5,
        birth_window: int = 14,
        min_detections: int = 1000,
        max_detections: int = 3000,
        *,
        num_tune: int = 1000,
        num_draws: int = 1000,
        target_accept: float = 0.9,
        cores: int = 4,
        chains: int = 4,
    ):
        # Prior on the emergence offset (days from series start to the rise). mu=0
        # because most bees emerge at/near their first detection; sigma allows slack.
        self.mu_emergence = mu_emergence
        self.sigma_emergence = sigma_emergence
        # Only the first birth_window days of each bee's series are fit (death-drop
        # exclusion). Tune up if emergence can drift well past first detection.
        self.birth_window = birth_window
        self.min_detections = min_detections
        self.max_detections = max_detections
        self.num_tune = num_tune
        self.num_draws = num_draws
        self.target_accept = target_accept
        self.cores = cores
        self.chains = chains

    def fit(
        self,
        num_detect,
        *,
        num_tune: Optional[int] = None,
        num_draws: Optional[int] = None,
        target_accept: Optional[float] = None,
        progress: bool = False,
        cores: Optional[int] = None,
        chains: Optional[int] = None,
    ):
        import pymc as pm
        import scipy.stats

        # Fall back to the instance defaults set in __init__ when not overridden.
        num_tune = self.num_tune if num_tune is None else num_tune
        num_draws = self.num_draws if num_draws is None else num_draws
        target_accept = self.target_accept if target_accept is None else target_accept
        cores = self.cores if cores is None else cores
        chains = self.chains if chains is None else chains

        # Same clip-and-normalize preprocessing as LifetimeEstimator.
        num_detections = num_detect.copy()
        num_detections -= self.min_detections
        num_detections = np.clip(num_detections, 0, self.max_detections)
        num_detections = num_detections / self.max_detections

        observed_data = (num_detections > 0.5).astype(int)
        days = np.arange(num_detections.shape[0]).astype(np.float64)

        model = pm.Model()
        with model:
            p_emergence = scipy.stats.norm.pdf(np.arange(len(days)), self.mu_emergence, self.sigma_emergence)
            p_emergence /= p_emergence.sum()

            emergence_offset = pm.Categorical("emergence_offset", p=p_emergence)
            switchpoint_emerged = pm.Deterministic("switchpoint_emerged", emergence_offset)

            probability_higher = pm.Beta("probability_higher", alpha=5, beta=1)
            probability_lower = pm.Beta("probability_lower", alpha=1, beta=5)

            # Mirror of death: low BEFORE emergence, high AT/AFTER. Unbounded above is
            # safe because the fit only sees the early window (no death-drop inside).
            rate = pm.math.switch(
                days >= switchpoint_emerged,
                probability_higher,
                probability_lower,
            )

            pm.Bernoulli("detections", rate, observed=observed_data)

            trace = pm.sample(
                tune=num_tune,
                draws=num_draws,
                progressbar=progress,
                target_accept=target_accept,
                cores=cores,
                chains=chains,
            )

        return model, trace, num_detections


def estimate_death_days(
    dfday: pd.DataFrame,
    *,
    hives: Optional[Iterable[str]] = None,
    estimator: Optional[LifetimeEstimator] = None,
    extra_days_after: int = 25,
    progress: bool = False,
    output_path: Optional[Path] = None,
    recalc: bool = False,
    birth_days: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Estimate each bee's death day via a per-bee changepoint MCMC fit.

    If ``birth_days`` (the output of :func:`estimate_birth_days`) is given, each
    bee's alive window starts at its estimated emergence daynum instead of the
    fixed 0 (first detection). Bees missing from ``birth_days`` fall back to 0, so
    the default ``birth_days=None`` reproduces the original behavior exactly.

    If ``output_path`` is given, every bee's result is appended to that CSV as
    soon as it is computed, so a crash never loses finished bees. Re-running with
    ``recalc=False`` (the default) resumes: bees already present in the file are
    skipped. ``recalc=True`` deletes any existing file and starts fresh. When
    ``output_path`` is None, behavior is unchanged (results are only returned).
    """
    if estimator is None:
        estimator = LifetimeEstimator()
    if hives is None:
        cfg = get_config()
        hives = cfg.hives

    has_uid = "uid" in dfday.columns
    id_col = "uid" if has_uid else "bee_id"
    out_cols = (
        ["hive", id_col, "bee_id", "estimated_death_daynum"]
        if has_uid
        else ["hive", "bee_id", "estimated_death_daynum"]
    )

    persist = output_path is not None
    if persist:
        output_path = Path(output_path)
        if recalc and output_path.exists():
            output_path.unlink()  # recalc=True -> true from-scratch run

    # Work-units (hive, id) already on disk, so resume skips them.
    done_keys = set()
    if persist and not recalc and output_path.exists():
        try:
            prev = pd.read_csv(
                output_path,
                usecols=lambda c: c in ("hive", id_col),  # tolerate schema drift
                on_bad_lines="skip",  # drop a torn final line from a mid-write crash
            )
            prev = prev.dropna(subset=["hive", id_col])
            done_keys = {(str(h), int(v)) for h, v in zip(prev["hive"], prev[id_col])}
        except Exception:
            done_keys = set()

    def _append_row(row: dict) -> None:
        df_row = pd.DataFrame([row]).reindex(columns=out_cols)  # stable column order
        write_header = not output_path.exists()  # header only on first write
        with open(output_path, "a", newline="") as f:
            df_row.to_csv(f, header=write_header, index=False)
            f.flush()
            os.fsync(f.fileno())  # commit to disk before the next multi-second fit

    # Fixed detection-series length shared by every bee. Padding all bees to this
    # length keeps the PyMC model graph shape constant, so PyTensor compiles the
    # sampler once instead of recompiling (~4s) for each distinct bee length. Use
    # the longest actual bee span (not the global daynum range) to keep the padding
    # — and thus the per-bee sampling cost — as small as possible.
    if len(dfday):
        spans = dfday.groupby(id_col)["daynum"]
        max_span = int((spans.max() - spans.min() + 1).max())
    else:
        max_span = 0
    fixed_len = max_span + extra_days_after

    # Optional per-bee emergence: when birth_days is given, start each bee's alive
    # window at its estimated birth daynum (instead of the fixed 0 = first detection).
    birth_lookup = {}
    if birth_days is not None and len(birth_days) and {
        "hive", id_col, "estimated_birth_daynum"
    }.issubset(birth_days.columns):
        for _h, _v, _bdn in zip(
            birth_days["hive"], birth_days[id_col], birth_days["estimated_birth_daynum"]
        ):
            if pd.notna(_h) and pd.notna(_v) and pd.notna(_bdn):
                birth_lookup[(str(_h), int(_v))] = float(_bdn)

    results = []
    for hive in hives:
        print(hive)
        dfsel = dfday[dfday["hive"] == hive]

        ids = dfsel[id_col].unique()
        for i, current_id in enumerate(ids):
            if i % 100 == 0:
                print(i, len(ids))

            if persist and (str(hive), int(current_id)) in done_keys:
                continue

            bee_data = dfsel[dfsel[id_col] == current_id].sort_values(by="daynum").copy()
            if bee_data.empty:
                continue
            hive_mode = bee_data["hive"].mode().values[0]
            bee_data = bee_data[bee_data["hive"] == hive_mode]

            full_days = np.arange(bee_data["daynum"].min(), bee_data["daynum"].max() + 1)
            bee_data = bee_data.set_index("daynum").reindex(full_days).reset_index()
            # Fill only numeric columns with 0 (pandas 3.0's strict str dtype rejects int fill on string columns)
            numeric_cols = bee_data.select_dtypes(include="number").columns
            bee_data[numeric_cols] = bee_data[numeric_cols].fillna(0)

            num_detect = bee_data["num_detections"].to_numpy()
            if len(num_detect) == 0:
                continue
            # Pad with trailing zeros (dead days) to the shared fixed length so the
            # model graph is identical across bees (compile once). A bee's span never
            # exceeds the global span, so this only ever appends zeros.
            num_detect = np.concatenate(
                (num_detect, np.zeros(max(fixed_len - len(num_detect), 0)))
            )[:fixed_len]

            if birth_lookup:
                # alive window starts at the estimated emergence; index into the
                # series = estimated_birth_daynum - first daynum, clamped in-range.
                _bdn = birth_lookup.get((str(hive), int(current_id)))
                if _bdn is not None:
                    sp = int(np.round(_bdn)) - int(bee_data["daynum"].iloc[0])
                    sp = max(0, min(sp, len(num_detect) - 1))
                else:
                    sp = 0
                model, trace, num_detections = estimator.fit(
                    num_detect, switchpoint_emerged=sp, progress=progress
                )
            else:
                model, trace, num_detections = estimator.fit(num_detect, progress=progress)

            death_day = trace.posterior["switchpoint_died"].mean().item()
            death_day_index = int(np.round(death_day))
            # daynums in bee_data are consecutive (full_days reindex), so the daynum
            # at any index is first_daynum + index. This stays valid when the
            # switchpoint lands in the trailing padding (death_day_index can exceed
            # len(bee_data) by more than 1 — the old loc[idx-1] then raised KeyError).
            estimated_death_daynum = bee_data["daynum"].iloc[0] + death_day_index

            row = {
                "bee_id": bee_data["bee_id"].mode().values[0] if has_uid else current_id,
                "hive": hive,
                "estimated_death_daynum": estimated_death_daynum,
            }
            if has_uid:
                row["uid"] = current_id

            if persist:
                _append_row(row)
                done_keys.add((str(hive), int(current_id)))  # guard within-run dups
            else:
                results.append(row)

    if persist:
        if output_path.exists():
            return pd.read_csv(output_path, on_bad_lines="skip")
        return pd.DataFrame(columns=out_cols)
    return pd.DataFrame(results)

def estimate_birth_days(
    dfday: pd.DataFrame,
    *,
    hives: Optional[Iterable[str]] = None,
    estimator: Optional[BirthEstimator] = None,
    extra_days_after: int = 25,
    progress: bool = False,
    output_path: Optional[Path] = None,
    recalc: bool = False,
) -> pd.DataFrame:
    """
    Estimate each bee's birth (emergence) day via a per-bee changepoint MCMC fit.

    Mirror of :func:`estimate_death_days`: same per-bee series construction, resume
    persistence, uid/hive handling and fixed-length padding. The only differences
    are that the fit looks at an EARLY WINDOW (``estimator.birth_window`` days) and
    extracts the *rising* changepoint ``switchpoint_emerged``. Run this BEFORE
    ``estimate_death_days`` and pass the result back in via its ``birth_days`` arg.
    """
    if estimator is None:
        estimator = BirthEstimator()
    if hives is None:
        cfg = get_config()
        hives = cfg.hives

    has_uid = "uid" in dfday.columns
    id_col = "uid" if has_uid else "bee_id"
    out_cols = (
        ["hive", id_col, "bee_id", "estimated_birth_daynum"]
        if has_uid
        else ["hive", "bee_id", "estimated_birth_daynum"]
    )

    persist = output_path is not None
    if persist:
        output_path = Path(output_path)
        if recalc and output_path.exists():
            output_path.unlink()  # recalc=True -> true from-scratch run

    # Work-units (hive, id) already on disk, so resume skips them.
    done_keys = set()
    if persist and not recalc and output_path.exists():
        try:
            prev = pd.read_csv(
                output_path,
                usecols=lambda c: c in ("hive", id_col),  # tolerate schema drift
                on_bad_lines="skip",  # drop a torn final line from a mid-write crash
            )
            prev = prev.dropna(subset=["hive", id_col])
            done_keys = {(str(h), int(v)) for h, v in zip(prev["hive"], prev[id_col])}
        except Exception:
            done_keys = set()

    def _append_row(row: dict) -> None:
        df_row = pd.DataFrame([row]).reindex(columns=out_cols)  # stable column order
        write_header = not output_path.exists()  # header only on first write
        with open(output_path, "a", newline="") as f:
            df_row.to_csv(f, header=write_header, index=False)
            f.flush()
            os.fsync(f.fileno())  # commit to disk before the next multi-second fit

    # Fixed birth-window length shared by every bee, so the PyMC graph compiles once.
    # Bounded by the longest actual span so very short seasons don't over-pad.
    if len(dfday):
        spans = dfday.groupby(id_col)["daynum"]
        max_span = int((spans.max() - spans.min() + 1).max())
    else:
        max_span = 0
    birth_fixed_len = min(estimator.birth_window, max_span) if max_span else estimator.birth_window
    birth_fixed_len = max(1, birth_fixed_len)

    results = []
    for hive in hives:
        print(hive)
        dfsel = dfday[dfday["hive"] == hive]

        ids = dfsel[id_col].unique()
        for i, current_id in enumerate(ids):
            if i % 100 == 0:
                print(i, len(ids))

            if persist and (str(hive), int(current_id)) in done_keys:
                continue

            bee_data = dfsel[dfsel[id_col] == current_id].sort_values(by="daynum").copy()
            if bee_data.empty:
                continue
            hive_mode = bee_data["hive"].mode().values[0]
            bee_data = bee_data[bee_data["hive"] == hive_mode]

            full_days = np.arange(bee_data["daynum"].min(), bee_data["daynum"].max() + 1)
            bee_data = bee_data.set_index("daynum").reindex(full_days).reset_index()
            numeric_cols = bee_data.select_dtypes(include="number").columns
            bee_data[numeric_cols] = bee_data[numeric_cols].fillna(0)

            num_detect = bee_data["num_detections"].to_numpy()
            if len(num_detect) == 0:
                continue
            # Early window only: first birth_fixed_len days (trailing-zero padded so
            # every bee has the same length -> the model graph compiles once).
            num_detect = np.concatenate(
                (num_detect, np.zeros(max(birth_fixed_len - len(num_detect), 0)))
            )[:birth_fixed_len]

            model, trace, num_detections = estimator.fit(num_detect, progress=progress)

            birth_day = trace.posterior["switchpoint_emerged"].mean().item()
            birth_day_index = int(np.round(birth_day))
            # daynums in bee_data are consecutive (full_days reindex), so the daynum
            # at the emergence index is first_daynum + index.
            estimated_birth_daynum = bee_data["daynum"].iloc[0] + birth_day_index

            row = {
                "bee_id": bee_data["bee_id"].mode().values[0] if has_uid else current_id,
                "hive": hive,
                "estimated_birth_daynum": estimated_birth_daynum,
            }
            if has_uid:
                row["uid"] = current_id

            if persist:
                _append_row(row)
                done_keys.add((str(hive), int(current_id)))  # guard within-run dups
            else:
                results.append(row)

    if persist:
        if output_path.exists():
            return pd.read_csv(output_path, on_bad_lines="skip")
        return pd.DataFrame(columns=out_cols)
    return pd.DataFrame(results)


def create_birth_df(df_tags):
    birth_records = []

    for _, row in df_tags.iterrows():
        hive = row['Hive']
        birthdate = row['Date'].date()  # Convert to date
        tag_ranges = []

        # Process first tag range
        if not pd.isnull(row['tag_start']) and not pd.isnull(row['tag_end']):
            tag_start = int(row['tag_start'])
            tag_end = int(row['tag_end'])
            tag_ranges.append(range(tag_start, tag_end + 1))  # Inclusive range

        # Process second tag range if present
        if not pd.isnull(row['tag_start2']) and not pd.isnull(row['tag_end2']):
            tag_start2 = int(row['tag_start2'])
            tag_end2 = int(row['tag_end2'])
            tag_ranges.append(range(tag_start2, tag_end2 + 1))  # Inclusive range

        # Combine all bee_ids
        for tag_range in tag_ranges:
            for bee_id in tag_range:
                birth_records.append({
                    'bee_id': float(bee_id),
                    'birthdate': birthdate,
                    'hive': hive
                })

    df_birth = pd.DataFrame(birth_records)

    # Assign uid to handle reused tags
    if not df_birth.empty:
        intervals = build_reuse_intervals(df_tags)
        if not intervals.empty:
            # Match each birth record to its generation via (hive, bee_id, intro_date)
            intervals_match = intervals.copy()
            intervals_match["birthdate"] = intervals_match["intro_date"].dt.date
            df_birth = df_birth.merge(
                intervals_match[["hive", "bee_id", "birthdate", "uid"]],
                on=["hive", "bee_id", "birthdate"],
                how="left",
            )
            # Fill any unmatched with bee_id
            df_birth["uid"] = df_birth["uid"].fillna(df_birth["bee_id"]).astype(int)
        else:
            df_birth["uid"] = df_birth["bee_id"].astype(int)

    return df_birth

def create_death_df(df_beedeath):
    # Drop rows where 'estimated_death_daynum' is NaN
    df_beedeath_clean = df_beedeath.dropna(subset=['estimated_death_daynum']).copy()

    # Convert 'estimated_death_daynum' to integer
    df_beedeath_clean['estimated_death_daynum'] = df_beedeath_clean['estimated_death_daynum'].astype(int)

    # Map day numbers to dates using bd.number_to_day
    cfg = get_config()
    df_beedeath_clean['deathdate'] = df_beedeath_clean['estimated_death_daynum'].apply(lambda x: cfg.number_to_day.get(x))

    # Keep only relevant columns
    cols = ['hive', 'bee_id', 'deathdate']
    if 'uid' in df_beedeath_clean.columns:
        cols = ['hive', 'bee_id', 'uid', 'deathdate']
    df_death = df_beedeath_clean[cols]

    return df_death


def create_birthdate_df(df_beebirth):
    """Map estimated_birth_daynum -> birthdate (mirror of create_death_df).

    Note: distinct from the tag-based create_birth_df; this consumes the changepoint
    estimate from estimate_birth_days / df_beebirth.csv.
    """
    # Drop rows where 'estimated_birth_daynum' is NaN
    df_beebirth_clean = df_beebirth.dropna(subset=['estimated_birth_daynum']).copy()

    # Convert 'estimated_birth_daynum' to integer
    df_beebirth_clean['estimated_birth_daynum'] = df_beebirth_clean['estimated_birth_daynum'].astype(int)

    # Map day numbers to dates using cfg.number_to_day
    cfg = get_config()
    df_beebirth_clean['birthdate'] = df_beebirth_clean['estimated_birth_daynum'].apply(lambda x: cfg.number_to_day.get(x))

    # Keep only relevant columns
    cols = ['hive', 'bee_id', 'birthdate']
    if 'uid' in df_beebirth_clean.columns:
        cols = ['hive', 'bee_id', 'uid', 'birthdate']
    df_birth = df_beebirth_clean[cols]

    return df_birth