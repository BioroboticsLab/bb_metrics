from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bb_metrics import tag_orientation as to


def tracks(angle=-.4, day="2026-07-01"):
    i = np.arange(40)
    return pd.DataFrame(dict(timestamp=pd.Timestamp(day, tz="UTC") +
                             pd.to_timedelta(i // 5 * 5 + i % 5 * .25, unit="s"),
                             cam_id=0, bee_id=7, orientation=angle, x_pixels=i * 100,
                             y_pixels=0, x_hive=i, y_hive=0.))


def identities():
    tags = pd.DataFrame(dict(Hive=["A", "A", "B"], tag_start=7, tag_end=7,
                             Date=["2026-07-01", "2026-07-03", "2026-07-01"]))
    return to.identity_intervals(tags, [("A", 4103)])


def test_opposite_mountings_are_visible_before_identity_assignment():
    raw = pd.concat([tracks(0).assign(track=1), tracks(np.pi).assign(track=2)])
    chords = to.extract_motion_chords(raw, convention="fixed", track_col="track")
    assert len(chords) == 64
    diagnostic = to.track_diagnostics(chords, "track")
    np.testing.assert_allclose(diagnostic.mean_delta.abs(), [0., np.pi])
    np.testing.assert_allclose(diagnostic.axial_concentration, 1.)
    np.testing.assert_allclose(chords.loc[chords.track == 1, "delta"], 0)
    np.testing.assert_allclose(chords.loc[chords.track == 2, "delta"].abs(), np.pi)
    assert np.isnan(to.compute_heading(0, 0))
    assert to.compute_heading(0, 1) == pytest.approx(np.pi / 2)


@pytest.mark.parametrize("convention", ["fixed", "legacy_180"])
def test_calibration_roundtrip(tmp_path, convention):
    cfg = SimpleNamespace(cam_hive_map={0: "A", 1: "B"}, saved_output_dir=tmp_path)
    raw = tracks(-.4 + (np.pi if convention == "legacy_180" else 0))
    path = tmp_path / "hour.parquet"
    pd.concat([raw, tracks(1, "2026-07-03")]).to_parquet(path)
    ids = identities()
    def extract():
        return to.extract_motion_chords_files([path], ids, cfg.cam_hive_map,
                                              convention=convention, cache=tmp_path / "cache")
    segments = extract()
    pd.testing.assert_frame_equal(segments, extract())
    assert len(segments) == 8
    offsets = to.estimate_orientation_offsets(segments, ids, convention=convention)
    assert offsets.status.tolist() == ["ok", "shared", "no_chords"]
    assert offsets.orientation_offset.iloc[0] == pytest.approx(.4)
    assert to.population_offset(offsets) == pytest.approx(.4, abs=.001)
    assert offsets.orientation_offset_ci.iloc[0] == pytest.approx(0)
    data = raw.iloc[:4].copy()
    data.index = [4, 4, 3, 0]
    data.iloc[1, 0] = pd.Timestamp("2026-07-02 22:00", tz="UTC")
    data.iloc[2, 0] = pd.Timestamp("2026-06-30 21:00", tz="UTC")
    data.iloc[3, 1] = 1
    result = to.apply_orientation_correction(data, offsets, cfg, convention=convention)
    pd.testing.assert_frame_equal(result[data.columns], data)
    np.testing.assert_allclose(result.orientation_tag, 2*np.pi - .4)
    assert to.wrap(result.orientation_corrected.iloc[0]) == pytest.approx(0)
    assert result.orientation_corrected.iloc[1:].isna().all()
    with pytest.raises(ValueError):
        to.apply_orientation_correction(data, offsets, cfg, convention="wrong")


def test_no_movement_and_insufficient_evidence():
    ids = identities()
    for data in (tracks().assign(x_hive=0), tracks().iloc[:4]):
        ch = to.extract_motion_chords(data, convention="fixed")
        seg = to._segments(ch, ids, {0: "A"})
        offsets = to.estimate_orientation_offsets(seg, ids, convention="fixed")
        assert not offsets.correction_valid.any()
        assert np.isnan(to.population_offset(offsets))


def test_release_is_versioned_and_does_not_move_latest(tmp_path):
    cfg = SimpleNamespace(saved_output_dir=tmp_path)
    ids = identities()
    ch = to.extract_motion_chords(tracks(-1.), convention="fixed")
    seg = to._segments(ch, ids, {0: "A"})
    offsets = to.estimate_orientation_offsets(seg, ids, convention="fixed")
    assert offsets.bad_tag.iloc[0] and offsets.correction_valid.iloc[0]
    cameras = to.check_orientation_convention(seg)
    assert cameras.offset.iloc[0] == pytest.approx(1.)
    first = to.save_calibration(cfg, offsets, cameras, {})
    to.so.set_latest(to.FOLDER, "v1", cfg)
    second = to.save_calibration(cfg, offsets, cameras, {})
    assert second.name == "v2"
    assert (first.parent / "LATEST").read_text().strip() == "v1"
    pd.testing.assert_frame_equal(offsets, to.load_orientation_offsets(cfg))
    checks = to.stability_checks(pd.concat([seg, seg.assign(cam_id=1, day=seg.day + pd.Timedelta(days=1))]))
    for pairs in checks.values():
        np.testing.assert_allclose(pairs.difference, 0)
