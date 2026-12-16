"""
Calibration helpers for corner points and pixel-to-cm factors.

CVAT annotations are used ONLY for spatial calibration:
- Corner point extraction (frame reference points for hive coordinate origin)
- Pixel-to-cm conversion (using known-length calibration boxes)

Note: Comb substrate annotations (empty cells, brood, honey, etc.) come from
a separate specialized annotation tool, not CVAT.

These functions are designed to be called from a notebook so you can
visualize and validate results. They take a config object (or use the
active bb_metrics config) for dataset-specific parameters.
"""

from pathlib import Path
import re
from typing import Iterable, List, Optional

import pandas as pd

from . import get_config

def parse_annotation_xml(xmlfilename: Path) -> pd.DataFrame:
    """Parse a CVAT-style XML file into a DataFrame of boxes/points."""
    import xml.etree.ElementTree as ET

    xml_path = Path(xmlfilename)
    tree = ET.parse(xml_path)
    root = tree.getroot()

    records = []

    for track in root.findall("track"):
        label = track.attrib["label"]
        tid = int(track.attrib["id"])

        # Bounding boxes
        for box in track.findall("box"):
            records.append(
                {
                    "track_id": tid,
                    "label": label,
                    "frame": int(box.attrib["frame"]),
                    "type": "box",
                    "xtl": float(box.attrib["xtl"]),
                    "ytl": float(box.attrib["ytl"]),
                    "xbr": float(box.attrib["xbr"]),
                    "ybr": float(box.attrib["ybr"]),
                    "points": None,
                    "outside": box.attrib.get("outside") == "1",
                }
            )

        # Points (may contain one or more coordinate pairs)
        for pts in track.findall("points"):
            frame = int(pts.attrib["frame"])
            raw_points = pts.attrib["points"]

            coords = []
            for pair in raw_points.split(";"):
                x, y = map(float, pair.split(","))
                coords.append((x, y))

            records.append(
                {
                    "track_id": tid,
                    "label": label,
                    "frame": frame,
                    "type": "points",
                    "xtl": None,
                    "ytl": None,
                    "xbr": None,
                    "ybr": None,
                    "points": coords,
                    # CVAT marks a track that has ended (object left the view) with
                    # outside="1"; such shapes are not real annotations.
                    "outside": pts.attrib.get("outside") == "1",
                }
            )

    return pd.DataFrame(records)


def build_cam_timestamps(
    base_dir: Path, prefix: str = "background_", subdir: Optional[str] = None
) -> pd.DataFrame:
    """
    Walk a directory tree of PNGs and extract camera id + timestamp from filenames.
    Searches subdirectories (e.g., cam-*/...) and uses bb_binary.parse_image_fname
    after stripping an optional prefix. With ``subdir``, reads only
    ``cam-*/<subdir>/*.png`` (see ``datafunctions.comb_background_source``).
    """
    from .datafunctions import (
        background_cam_dirs,
        cam_from_path,
        parse_background_image_fname,
    )

    rows = []
    skipped = []
    base_dir = Path(base_dir)
    if subdir:
        all_pngs = sorted(
            p for d in background_cam_dirs(base_dir, subdir) for p in d.glob("*.png")
        )
    else:
        all_pngs = sorted(p for p in base_dir.rglob("*.png"))
    if not all_pngs and not subdir:
        # explicit cam-* glob (in case the filesystem behaves oddly)
        all_pngs = sorted(base_dir.glob("cam-*/*.png"))
    for p in all_pngs:
        # The camera may live in the filename or only in the 'cam-<n>/' directory
        # (Berlin 2026 writes 'background_<TS>Z.png' with no camera in the name).
        try:
            camera, ts = parse_background_image_fname(
                p.name, prefix=prefix, cam_hint=cam_from_path(p)
            )
        except Exception:
            skipped.append(p.name)
            continue
        rows.append(
            {
                "filename": p.name,
                "camera": int(camera),
                "timestamp": ts,
            }
        )

    if skipped:
        print(
            f"WARNING: {len(skipped)} PNG file(s) under {base_dir} could not be parsed, "
            f"e.g. {skipped[:3]}"
        )

    if not rows:
        where = f"{base_dir}/cam-*/{subdir}/" if subdir else str(base_dir)
        print(f"ERROR: No matching PNG files found under {where}.")
        raise FileNotFoundError(
            f"No matching PNG files under {where}. Expected filenames like "
            f"'{prefix}cam-<n>_<TS>Z[--<TS>Z].png', or '{prefix}<TS>Z.png' inside a "
            f"'cam-<n>/' directory."
        )

    df_cam_timestamps = (
        pd.DataFrame(rows)
        .sort_values(["camera", "timestamp"])
        .reset_index(drop=True)
    )
    return df_cam_timestamps


def infer_hive_from_path(p: Path) -> Optional[str]:
    """Guess hive letter from a filename/path."""
    m = re.search(r"hive[_\- ]?([A-D])", str(p), flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return None


def _get_cfg_param(cfg, name: str, default=None):
    if hasattr(cfg, name):
        return getattr(cfg, name)
    if default is not None:
        return default
    raise AttributeError(f"Config missing required attribute '{name}'")


def corner_points_from_annotations(
    xml_dfs: List[pd.DataFrame],
    xmlfiles: Iterable[Path],
    cam_timestamps: pd.DataFrame,
    cfg=None,
) -> pd.DataFrame:
    """
    Extract left/right corner points from annotations and attach timestamps.

    On stitched (side-by-side) videos the two corners can be annotated either as one
    two-point shape per frame or as a separate single-point track per camera; each
    point is assigned to a camera by which half of the video it lies in.

    Returns DataFrame with columns: hive, cam, timestamp, corner_x, corner_y, midday_utc.
    """
    if cfg is None:
        cfg = get_config()

    SCALE_FACTOR = _get_cfg_param(cfg, "SCALE_FACTOR", 2.0)
    XPIXELS = _get_cfg_param(cfg, "xpixels")
    YPIXELS = _get_cfg_param(cfg, "ypixels")
    hive_cam_map = _get_cfg_param(cfg, "hive_cam_map")
    annot_stitched = getattr(cfg, "annot_stitched", True)  # if annotations are on stitched images

    # Frame index per camera
    # Create separate frame indices for each camera to handle different image counts
    cam_frames_list = []
    for cam in cam_timestamps["camera"].unique():
        cam_data = (
            cam_timestamps[cam_timestamps["camera"] == cam]
            .sort_values("timestamp")
            .reset_index(drop=True)
            .assign(frame=lambda d: d.index, cam=cam)
            [["cam", "frame", "timestamp"]]
        )
        cam_frames_list.append(cam_data)

    cam_frames = pd.concat(cam_frames_list, ignore_index=True)

    records = []
    xmlfiles = list(xmlfiles)

    # Get max frame count per camera for validation
    cam_max_frames = cam_frames.groupby("cam")["frame"].max().to_dict()

    for i, xdf in enumerate(xml_dfs):
        hive = infer_hive_from_path(xmlfiles[i]) if i < len(xmlfiles) else None
        if hive is None:
            hive = chr(ord("A") + i)
        if hive not in hive_cam_map:
            continue

        left_cam, right_cam = hive_cam_map[hive]

        is_point = (xdf["type"].str.lower() == "points") & ~xdf["outside"]
        pts_df = xdf.loc[is_point, ["frame", "points"]]

        # (frame, cam, x, y), scaled to full resolution
        cam_points = []
        for frame, pts in zip(pts_df["frame"].astype(int), pts_df["points"]):
            if annot_stitched:
                # Every point on a frame is pooled, so both ways of annotating work:
                # one two-point shape per frame ('x1,y1;x2,y2', Berlin/Konstanz 2025)
                # or one single-point track per camera (Berlin 2026). Each point goes
                # to the camera whose half of the side-by-side composite it lies in;
                # after scaling each half is XPIXELS wide.
                for x, y in pts:
                    x, y = x * SCALE_FACTOR, y * SCALE_FACTOR
                    if x < XPIXELS:
                        cam_points.append((frame, left_cam, x, y))
                    else:
                        cam_points.append((frame, right_cam, x - XPIXELS, y))
            elif len(pts) >= 2:
                # Separate (non-stitched) images: one shape holds both corners,
                # the leftmost being the left camera's.
                pts_sorted = sorted(pts, key=lambda t: t[0])
                (x_left, y_left), (x_right, y_right) = pts_sorted[0], pts_sorted[-1]
                cam_points.append((frame, left_cam, x_left * SCALE_FACTOR, y_left * SCALE_FACTOR))
                cam_points.append((frame, right_cam, x_right * SCALE_FACTOR, y_right * SCALE_FACTOR))

        # Corner points are kept in top-left origin (image convention)
        # to match trajectory coordinates and all other pixel data
        for frame, cam, x, y in cam_points:
            # Only add records for cameras that have this frame
            if cam in cam_max_frames and frame <= cam_max_frames[cam]:
                records.append(
                    {
                        "hive": hive,
                        "frame": frame,
                        "cam": cam,
                        "corner_x": float(x),
                        "corner_y": float(y),
                    }
                )

    points_by_frame = pd.DataFrame.from_records(records)
    if points_by_frame.empty:
        print("ERROR: No usable point annotations found in XMLs.")
        return pd.DataFrame(
            columns=["hive", "cam", "timestamp", "corner_x", "corner_y", "midday_utc"]
        )

    dup = points_by_frame.duplicated(["cam", "frame"], keep=False)
    if dup.any():
        dup_summary = (
            points_by_frame[dup]
            .groupby(["hive", "cam"])["frame"]
            .agg(first_frame="min", last_frame="max", n_points="count")
        )
        raise ValueError(
            "More than one corner point for the same camera on the same frame - each "
            "camera needs exactly one (look for a duplicate or leftover corner track, "
            "or two points on the same half of the video):\n" + dup_summary.to_string()
        )

    merged = (
        points_by_frame
        .merge(cam_frames, on=["cam", "frame"], how="left")
        .sort_values(["hive", "cam", "frame"])
        [["hive", "cam", "frame", "timestamp", "corner_x", "corner_y"]]
        .reset_index(drop=True)
    )

    # Check for missing timestamps (annotations on frames without corresponding images)
    missing_ts = merged["timestamp"].isna()
    if missing_ts.any():
        missing_details = merged[missing_ts][["hive", "cam", "frame"]].drop_duplicates()
        print(f"WARNING: {missing_ts.sum()} annotations could not be matched to image timestamps:")
        for _, row in missing_details.iterrows():
            print(f"  Hive {row['hive']}, cam-{row['cam']}, frame {row['frame']}")
        print("  This typically means annotations reference frames beyond available images for that camera.")
        # Drop rows with missing timestamps
        merged = merged[~missing_ts].copy()

    if merged.empty:
        print("ERROR: No annotations could be matched to image timestamps.")
        return pd.DataFrame(
            columns=["hive", "cam", "timestamp", "corner_x", "corner_y", "midday_utc"]
        )

    merged["midday_utc"] = merged["timestamp"].dt.floor("D") + pd.Timedelta(hours=12)
    merged = merged[["hive", "cam", "timestamp", "corner_x", "corner_y", "midday_utc"]]
    return merged


def pixels_per_cm_from_boxes(
    xml_dfs: List[pd.DataFrame],
    xmlfiles: Iterable[Path],
    cfg=None,
) -> pd.DataFrame:
    """
    Compute pixels-per-cm per hive/cam using calibration boxes in the last frame.
    """
    if cfg is None:
        cfg = get_config()

    SCALE_FACTOR = _get_cfg_param(cfg, "SCALE_FACTOR", 1.0)
    KNOWN_LENGTH_CM = _get_cfg_param(cfg, "KNOWN_LENGTH_CM")
    hive_cam_map = _get_cfg_param(cfg, "hive_cam_map")

    records = []
    xmlfiles = list(xmlfiles)

    for i, xdf in enumerate(xml_dfs):
        hive = infer_hive_from_path(xmlfiles[i]) if i < len(xmlfiles) else None
        if hive is None:
            hive = chr(ord("A") + i)
        if hive not in hive_cam_map:
            continue

        left_cam, right_cam = hive_cam_map[hive]
        boxes = xdf.loc[xdf["type"].str.lower() == "box", ["frame", "xtl", "ytl", "xbr", "ybr"]].copy()
        if boxes.empty:
            continue

        last_frame = boxes["frame"].max()
        last_boxes = boxes.loc[boxes["frame"] == last_frame].sort_values("xtl").reset_index(drop=True)

        for j, (_, row) in enumerate(last_boxes.iterrows()):
            w = abs(row["xbr"] - row["xtl"])
            h = abs(row["ybr"] - row["ytl"])
            long_dim_px = max(w, h)

            cam = left_cam if j == 0 else right_cam
            px_per_cm = long_dim_px / KNOWN_LENGTH_CM * SCALE_FACTOR
            records.append({"hive": hive, "cam": cam, "pixels_per_cm": px_per_cm})

    df_px_per_cm = (
        pd.DataFrame(records)
        .sort_values(["hive", "cam"])
        .reset_index(drop=True)
    )
    return df_px_per_cm


def constant_calibration_tables(
    cfg=None,
    pixels_per_cm=None,
    corner_x=350.0,
    corner_y=5160.0,
) -> tuple:
    """
    Build synthetic (df_cornerpoints, df_px_per_cm) for an in-season "quick view"
    run that skips notebook 0 (no CVAT corner-point annotations, no per-camera
    px/cm calibration yet).

    Produces one row per camera in cfg.hive_cam_map, with the SAME column schemas
    that corner_points_from_annotations / pixels_per_cm_from_boxes emit, so the
    returned tables are drop-in replacements for df_cornerpoints.csv /
    df_px_per_cm.csv when running "1 - Process trajectories".

    Args:
      cfg: bb_metrics config (defaults to the active config).
      pixels_per_cm: constant px/cm. Scalar applied to all cams, or a {cam: value}
        dict. Defaults to cfg.pixels_per_cm_approx.
      corner_x, corner_y: pixel coords of the (assumed) corner point in the
        rotated/analysis frame. Scalar applied to all cams, or a {cam: value} dict.
        The defaults (350, 5160) are a rough global estimate of the real Berlin
        corner so that y_hive lands in the expected mostly-negative range; this
        makes position metrics (exit distance, frame histograms) approximate but
        usable until the real per-camera calibration is entered at season end.

    Returns:
      (df_cornerpoints, df_px_per_cm)
        df_cornerpoints columns: [hive, cam, timestamp, corner_x, corner_y, midday_utc]
        df_px_per_cm    columns: [hive, cam, pixels_per_cm]
    """
    if cfg is None:
        cfg = get_config()

    hive_cam_map = _get_cfg_param(cfg, "hive_cam_map")
    if pixels_per_cm is None:
        pixels_per_cm = _get_cfg_param(cfg, "pixels_per_cm_approx")

    # A single timestamp at season start (UTC midday) covers every detection: the
    # converter's merge_asof (backward, then nearest) always resolves to this row.
    midday = pd.Timestamp(cfg.startday).tz_localize("UTC") + pd.Timedelta(hours=12)

    def _per_cam(value, cam):
        return float(value[cam]) if isinstance(value, dict) else float(value)

    corner_records, px_records = [], []
    for hive, cams in hive_cam_map.items():
        for cam in cams:
            # cam MUST be int: trajectory cam_id is float after pd.to_numeric, and
            # int == float matches, but int == "cam-0" would not.
            cam = int(cam)
            corner_records.append({
                "hive": hive,
                "cam": cam,
                "timestamp": midday,
                "corner_x": _per_cam(corner_x, cam),
                "corner_y": _per_cam(corner_y, cam),
                "midday_utc": midday,
            })
            px_records.append({
                "hive": hive,
                "cam": cam,
                "pixels_per_cm": _per_cam(pixels_per_cm, cam),
            })

    df_cornerpoints = (
        pd.DataFrame(corner_records).sort_values(["hive", "cam"]).reset_index(drop=True)
    )
    df_px_per_cm = (
        pd.DataFrame(px_records).sort_values(["hive", "cam"]).reset_index(drop=True)
    )
    return df_cornerpoints, df_px_per_cm


# ---------------------------------------------------------------------------
# Legacy per-camera orientation calibration
# ---------------------------------------------------------------------------
# Trajectory `orientation` is the decoder's tag angle. The legacy estimate of body orientation is
#     orientation_corrected = wrap(sign * orientation + offset)
# with sign in {+1, -1} and offset in radians, per camera. Both are calibrated from data (travel
# direction of clearly moving bees) and recorded per season in
# saved_output/calibration/orientation.json, so every analysis uses the same values.

def _wrap(a):
    import numpy as np
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


def calibrate_orientation(traj: pd.DataFrame, move_min_px: float = 8.0,
                          move_max_px: float = 200.0, max_dt_s: float = 0.6) -> dict:
    """Sign and offset that map `orientation` onto the travel direction of moving bees.

    traj: one camera's trajectory rows (bee_id, timestamp, x_pixels, y_pixels, orientation),
    analysis frame. Uses steps between consecutive detections of a bee that are short in time
    (<= max_dt_s) and clearly displaced (move_min_px..move_max_px). Both signs are tried; the one
    with the more concentrated residual wins. R (resultant length, 0..1) measures how well heading
    follows travel; below ~0.3 the calibration is weak (bees also walk sideways and backwards).

    Same method as the hygienic v6 notebook (Region 1), which gave +1 / -175.8 deg for Konstanz
    2025 cam 1.
    """
    import numpy as np
    d = traj.sort_values(["bee_id", "timestamp"])
    g = d.groupby("bee_id")
    dx = g["x_pixels"].diff().to_numpy()
    dy = g["y_pixels"].diff().to_numpy()
    dt = g["timestamp"].diff().dt.total_seconds().to_numpy()
    step = np.hypot(dx, dy)
    good = (np.isfinite(step) & (step >= move_min_px) & (step <= move_max_px)
            & np.isfinite(dt) & (dt <= max_dt_s))
    psi = np.arctan2(dy[good], dx[good])
    ori = d["orientation"].to_numpy(float)[good]

    def stats(resid):
        r = _wrap(resid)
        c, s = np.cos(r).mean(), np.sin(r).mean()
        return float(np.arctan2(s, c)), float(np.hypot(c, s))

    m_plus, r_plus = stats(psi - ori)      # sign +1
    m_minus, r_minus = stats(psi + ori)    # sign -1
    sign, off, R = (1, m_plus, r_plus) if r_plus >= r_minus else (-1, m_minus, r_minus)
    return dict(sign=int(sign), offset_rad=off, offset_deg=float(np.degrees(off)), R=R,
                R_other_sign=float(min(r_plus, r_minus)), n_steps=int(good.sum()),
                move_min_px=move_min_px, move_max_px=move_max_px, max_dt_s=max_dt_s)


def heading(orientation, sign: int, offset_rad: float):
    """Legacy camera-adjusted orientation. For movement heading see tag_orientation.compute_heading."""
    import numpy as np
    return _wrap(sign * np.asarray(orientation, float) + offset_rad)


def load_orientation(cfg=None, cam=None, candidates=None) -> dict:
    """The recorded orientation calibration, saved_output/calibration/orientation.json.
    Returns {cam: {sign, offset_rad, ...}} with int keys, or one camera's entry if `cam` is given."""
    from . import saved_output as so
    rec = so.load("orientation", "calibration", cfg, verbose=False, candidates=candidates)
    cams = {int(k): v for k, v in rec["cams"].items()}
    return cams if cam is None else cams[int(cam)]
