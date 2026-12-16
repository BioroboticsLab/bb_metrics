"""Per-bee tag calibration. All angles are radians in image coordinates (y down).

Heading describes displacement. Tag and corrected orientations describe how the
tag and body point. No population or camera fit is applied to individual offsets.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from . import saved_output as so
from .uid import build_reuse_intervals

COLUMNS = ["timestamp", "cam_id", "bee_id", "x_pixels", "y_pixels",
           "x_hive", "y_hive", "orientation"]
KEY = ["hive", "uid"]
FOLDER = "tag_orientation"
TAU = 2 * np.pi


def wrap(angle):
    """Signed angular difference in [-π, π)."""
    return (angle + np.pi) % TAU - np.pi


def compute_heading(dx, dy):
    """Direction of a pixel displacement. Stationary points have no heading."""
    return np.where(np.hypot(dx, dy) > 0, np.arctan2(dy, dx), np.nan)


def _tag_angle(raw, convention):
    if convention not in ("legacy_180", "fixed"):
        raise ValueError("Specify the trajectory convention: legacy_180 or fixed")
    return (raw + (np.pi if convention == "legacy_180" else 0)) % TAU


def identity_intervals(tags, shared_uids=()):
    """Local introduction days, with ambiguous reuses masked until next use.

    shared_uids contains (hive, new_uid) pairs. No lifetime or p_real filter.
    Retain masked rows so an earlier identity cannot extend into an overlap.
    """
    ids = build_reuse_intervals(tags)
    ids["intro_date"] = ids.intro_date.dt.normalize()
    if ids.duplicated(["hive", "bee_id", "intro_date"]).any():
        raise ValueError("Multiple introductions of a tag on one day")
    shared = set(shared_uids)
    keys = list(zip(ids.hive, ids.uid))
    if shared.difference(keys):
        raise ValueError("Shared identities do not match introduction log")
    ids["ambiguous"] = [k in shared for k in keys]
    return ids


def _lookup(df, intervals, cam_hive_map):
    """Match only after introduction, preserving row order and duplicate indices."""
    hive = df.cam_id.map(cam_hive_map)
    if hive.isna().any():
        raise ValueError("Unknown camera")
    day = df.timestamp.dt.tz_convert("Europe/Berlin").dt.tz_localize(None).dt.normalize()
    left = pd.DataFrame(dict(hive=hive, bee_id=df.bee_id.astype("int64"),
                             intro_date=day.astype("datetime64[ns]"))).reset_index(drop=True)
    by = ["hive", "bee_id"]
    # A camera-hour normally has just one day and a small set of tag IDs.
    unique = left.drop_duplicates().sort_values("intro_date")
    right = intervals.astype({"intro_date": "datetime64[ns]", "bee_id": "int64"})
    matched = pd.merge_asof(unique, right.sort_values("intro_date"), by=by, on="intro_date")
    return left.merge(matched, on=by + ["intro_date"], how="left", sort=False, validate="m:1")


# Non-overlapping first-passage chords, following the Berlin pilot.
def _chords(key, t, x, y, xp, yp, ori, gap_ms, dmin, tmax_ms, min_straight):
    n = len(t)
    # segment ids
    seg = np.empty(n, np.int64)
    s = 0
    for i in range(n):
        if i > 0 and (key[i] != key[i - 1] or t[i] - t[i - 1] > gap_ms):
            s += 1
        seg[i] = s
    # Adjacent chords can share an endpoint, so up to n - 1 can qualify.
    oi = np.empty(n, np.int64)
    oj = np.empty(n, np.int64)
    head = np.empty(n)
    orim = np.empty(n)
    orir = np.empty(n)
    straight = np.empty(n)
    dur = np.empty(n)
    m = 0
    i = 0
    while i < n - 1:
        j = i + 1
        path = 0.0
        found = False
        while j < n and seg[j] == seg[i] and t[j] - t[i] <= tmax_ms:
            path += np.hypot(x[j] - x[j - 1], y[j] - y[j - 1])
            if np.hypot(x[j] - x[i], y[j] - y[i]) >= dmin:
                found = True
                break
            j += 1
        if not found:
            i += 1
            continue
        d = np.hypot(x[j] - x[i], y[j] - y[i])
        st = d / path if path > 0 else 0.0
        if st >= min_straight:
            c = 0.0
            sn = 0.0
            for k in range(i, j + 1):
                c += np.cos(ori[k])
                sn += np.sin(ori[k])
            oi[m] = i
            oj[m] = j
            dx = xp[j] - xp[i]
            dy = yp[j] - yp[i]
            head[m] = np.arctan2(dy, dx) if dx or dy else np.nan
            orim[m] = np.arctan2(sn, c)
            orir[m] = np.hypot(c, sn) / (j - i + 1)
            straight[m] = st
            dur[m] = (t[j] - t[i]) / 1000.0
            m += 1
        i = j
    return seg, oi[:m], oj[:m], head[:m], orim[:m], orir[:m], straight[:m], dur[:m]


try:
    from numba import njit
except ImportError:
    pass  # Pure Python is useful for small examples.
else:
    _chords = njit(nogil=True, cache=True)(_chords)


def extract_motion_chords(traj, *, convention, track_col=None, gap_s=0.5,
                          distance_cm=1.0, duration_s=3.0, straightness=0.8):
    """Measure movement before assigning individuals, within one camera-hour file.

    Supply track_col for simultaneous carriers of the same tag. Keep the signed
    residual and both angles per chord: opposite mountings can cancel in a mean.
    Tracklets must already be separated upstream for overlapping identities.
    """
    cols = ["cam_id", "bee_id"]
    if track_col:
        cols.append(track_col)
    d = traj.dropna(subset=list(dict.fromkeys(COLUMNS + cols))).copy()
    d["day"] = d.timestamp.dt.tz_convert("Europe/Berlin").dt.tz_localize(None).dt.normalize()
    cols.append("day")
    d = d.sort_values(cols + ["timestamp"])
    key = d.groupby(cols, observed=True).ngroup().to_numpy(dtype=np.int64)
    t = d.timestamp.to_numpy(dtype="datetime64[ms]").astype(np.int64)
    coords = [d[c].to_numpy(float) for c in ("x_hive", "y_hive", "x_pixels", "y_pixels")]
    ori = _tag_angle(d.orientation.to_numpy(float), convention)
    seg, i, j, head, tag, strength, straight, duration = _chords(
        key, t, *coords, ori, gap_s * 1000, distance_cm, duration_s * 1000, straightness)
    out = d.iloc[i][cols + ["timestamp"]].reset_index(drop=True)
    out["end_timestamp"] = d.timestamp.iloc[j].array
    out["segment"] = seg[i]
    out["heading"] = head
    out["orientation_tag"] = tag % TAU
    out["delta"] = wrap(head - tag)
    out["tag_concentration"] = strength
    out["straightness"] = straight
    out["duration_s"] = duration
    return out.loc[np.isfinite(head) & (strength > np.finfo(float).eps)].reset_index(drop=True)


def track_diagnostics(chords, track_col="track_id"):
    """Inspect both mounting directions without fitting or assigning a carrier.

    The first circular moment cancels for opposing modes. The second remains
    concentrated, so retain it alongside the individual signed chord residuals.
    Use track IDs unique within the recording or call separately per file.
    """
    keys = ["cam_id", "bee_id", "day", track_col]
    d = chords.assign(c=np.cos(chords.delta), s=np.sin(chords.delta),
                      c2=np.cos(2 * chords.delta), s2=np.sin(2 * chords.delta))
    grouped = d.groupby(keys, observed=True)
    stats = grouped[["c", "s", "c2", "s2"]].mean()
    return pd.DataFrame(dict(n_chords=grouped.size(), mean_delta=np.arctan2(stats.s, stats.c),
                             resultant_length=np.hypot(stats.c, stats.s),
                             axial_concentration=np.hypot(stats.c2, stats.s2))).reset_index()


def _segments(chords, identities, cam_hive_map):
    match = _lookup(chords, identities, cam_hive_map)
    d = chords.reset_index(drop=True).copy()
    d["hive"] = match.hive
    d["uid"] = match.uid.where(match.ambiguous.eq(False))
    d["cos"] = np.cos(d.delta)
    d["sin"] = np.sin(d.delta)
    d["n"] = 1
    return d.groupby(KEY + ["cam_id", "day", "segment"], observed=True,
                     as_index=False)[["cos", "sin", "n"]].sum()


def extract_motion_chords_files(files, identities, cam_hive_map, *, convention,
                                workers=1, cache=None, **settings):
    """Reduce each file to segment sums. Optional resumable cache on scratch.

    Segment rows remain distinct across files even if local segment IDs repeat.
    Cache depends on inputs, source code, convention, identity map and settings.
    """
    files = sorted(map(Path, files))
    if not files or len(files) != len(set(files)):
        raise ValueError("Expected a nonempty list of distinct camera-hour files")
    if cache is not None:
        digest = sha256(Path(__file__).read_bytes())
        digest.update(identities.to_csv(index=False).encode())
        digest.update(repr((cam_hive_map, convention, settings)).encode())
        cache = Path(cache) / digest.hexdigest()
        cache.mkdir(parents=True, exist_ok=True)

    def one(path):
        if cache is not None:
            stat = path.stat()
            key = sha256(str((path.resolve(), stat.st_size, stat.st_mtime_ns)).encode()).hexdigest()
            target = cache / (key + ".parquet")
            if target.exists():
                return pd.read_parquet(target)
        columns = COLUMNS + ([settings["track_col"]] if settings.get("track_col") else [])
        traj = pd.read_parquet(path, columns=columns)
        chords = extract_motion_chords(traj, convention=convention, **settings)
        result = _segments(chords, identities, cam_hive_map)
        if cache is not None:
            with NamedTemporaryFile(dir=cache, delete=False) as tmp:
                result.to_parquet(tmp.name, index=False)
            Path(tmp.name).replace(target)
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return pd.concat(pool.map(one, files), ignore_index=True)


def _summary(segments, keys):
    totals = segments.groupby(keys, observed=True)[["sin", "cos", "n"]].sum()
    totals["offset"] = np.arctan2(totals.sin, totals.cos)
    totals["resultant_length"] = np.hypot(totals.sin, totals.cos) / totals.n
    return totals.reset_index()


def check_orientation_convention(segments):
    """Camera diagnostics only. A second peak at π warrants track-level inspection."""
    return _summary(segments, ["cam_id"])


def estimate_orientation_offsets(segments, identities, *, convention, min_chords=30,
                                 min_segments=8, bootstrap=300, seed=0, bad_tag_deg=30):
    """Uncentred chord-weighted circular means and segment bootstrap 95% half-widths."""
    _tag_angle(0, convention)
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in segments.groupby(KEY, observed=True):
        z = g["cos"].to_numpy() + 1j * g["sin"].to_numpy()
        total = z.sum()
        n = int(g.n.sum())
        row = dict(zip(KEY, key), n_chords=n, n_segments=len(z), n_days=g.day.nunique(),
                   n_cameras=g.cam_id.nunique(), resultant_length=abs(total) / n,
                   status="insufficient")
        if n >= min_chords and len(z) >= min_segments:
            if np.isclose(abs(total), 0):
                row.update(status="undefined")
            else:
                angle = np.angle(total)
                samples = [np.angle(rng.choice(z, size=len(z)).sum()) for _ in range(bootstrap)]
                ci = np.quantile(np.abs(wrap(np.array(samples) - angle)), .95)
                row.update(status="ok", orientation_offset=angle, orientation_offset_ci=ci)
        rows.append(row)
    result = identities.merge(pd.DataFrame(rows, columns=KEY + [
        "n_chords", "n_segments", "n_days", "n_cameras", "resultant_length", "status",
        "orientation_offset", "orientation_offset_ci"]), how="left", on=KEY, validate="1:1")
    for col in ("n_chords", "n_segments", "n_days", "n_cameras"):
        result[col] = result[col].fillna(0).astype(int)
    result["status"] = result.status.fillna("no_chords").mask(result.ambiguous, "shared")
    result["correction_valid"] = result.status.eq("ok")
    result["orientation_offset"] = result.orientation_offset.astype(float).where(result.correction_valid)
    result["bad_tag"] = result.orientation_offset.abs().gt(np.radians(bad_tag_deg))
    result["convention"] = convention
    return result


def population_offset(offsets):
    """Pilot circular mode among precise estimates, for reporting only."""
    a = offsets.loc[offsets.correction_valid & (offsets.orientation_offset_ci < np.radians(10)),
                    "orientation_offset"].to_numpy(float)
    if not len(a):
        return np.nan
    grid = np.radians(np.arange(-180, 180, .1))
    density = sum(np.exp(50 * np.cos(grid[:, None] - chunk)).sum(axis=1)
                  for chunk in np.array_split(a, 1 + len(a) // 256))
    return grid[density.argmax()]


def load_orientation_offsets(cfg=None, version=None):
    return so.load(FOLDER, FOLDER, cfg, version=version)


def apply_orientation_correction(traj, offsets, cfg, *, convention):
    """Return a copy with rotation-normalized tag angles and nullable body estimates."""
    if offsets.empty or not offsets.convention.eq(convention).all():
        raise ValueError("Calibration and trajectory conventions must match")
    if offsets.duplicated(KEY).any():
        raise ValueError("Duplicate calibration identities")
    out = traj.copy()
    tag = _tag_angle(out.orientation.to_numpy(float), convention)
    match = _lookup(out, offsets, cfg.cam_hive_map)
    valid = match.correction_valid.eq(True) & match.ambiguous.eq(False)
    out["orientation_tag"] = tag
    out["orientation_corrected"] = (tag + match.orientation_offset.where(valid).to_numpy(float)) % TAU
    return out


def stability_checks(segments):
    """Compare camera sides and alternate local days. No fits feed back into calibration."""
    results = {}
    daily = segments.assign(split=segments.day.dt.dayofyear % 2)
    for name, frame, column in [("days", daily, "split"), ("sides", segments, "cam_id")]:
        summary = _summary(frame, KEY + [column]).sort_values(KEY + [column])
        summary["side"] = summary.groupby(KEY).cumcount()
        pairs = summary.pivot(index=KEY, columns="side", values="offset")
        pairs = pairs.reindex(columns=[0, 1]).dropna()
        pairs.columns = ["first", "second"]
        pairs["difference"] = wrap(pairs["second"] - pairs["first"])
        # Offsets estimated on the first subset predict the second independently.
        pairs["uncorrected_error"] = pairs["second"].abs()
        pairs["corrected_error"] = pairs["difference"].abs()
        results[name] = pairs.reset_index()
    return results


def save_calibration(cfg, offsets, cameras, parameters, *, figures=None):
    """Publish a complete new version atomically. Never move LATEST."""
    from tempfile import TemporaryDirectory
    if not offsets.correction_valid.any():
        raise ValueError("No valid offsets to save")
    version, target = so.next_version(FOLDER, cfg, create=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = population_offset(offsets)
    metadata = dict(parameters, version=version, population_offset=float(mode) if np.isfinite(mode) else None,
                    population_offset_applied=False,
                    convention=offsets.convention.unique().item(),
                    module_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    with TemporaryDirectory(dir=target.parent) as stage:
        root = Path(stage)
        offsets.to_parquet(root / f"{FOLDER}_{version}.parquet", index=False)
        cameras.to_parquet(root / f"camera_summary_{version}.parquet", index=False)
        (root / "parameters.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        (root / "README.md").write_text(
            "# Tag orientation calibration\n\n"
            "One row per (hive, uid). Angles in radians, positive clockwise. "
            "Add orientation_offset to orientation_tag modulo 2π only for valid rows. "
            "Population and camera estimates are diagnostic only. Use "
            "bb_metrics.tag_orientation.apply_orientation_correction with the source convention. "
            "See parameters.json for inputs and settings.\n")
        for name, figure in (figures or {}).items():
            (root / "figures").mkdir(exist_ok=True)
            figure.savefig(root / "figures" / f"{name}.png", dpi=150, bbox_inches="tight")
        root.rename(target)
    return target
