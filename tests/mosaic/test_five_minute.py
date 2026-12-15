# Copyright (c) 2026 jacobdavidson
# SPDX-License-Identifier: MIT
"""The five-minute feature, its build and its parity with a direct BB Metrics run."""

import gzip
import hashlib
import importlib.metadata
import inspect
import json
import pickle
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mosaic.core.track_converter")

import bb_metrics
from bb_metrics import mosaic as bb_mosaic
from bb_metrics.mosaic import (
    bbmetrics_five_minute,
    build,
    fingerprint,
    parity,
    results,
    synthetic,
)
from bb_metrics.mosaic import (
    stage as staging,
)

PERIOD = "5min"
PERIOD_SECONDS = 300.0
ORIGIN = pd.Timestamp("2025-09-10T00:00:00Z")
MIDNIGHT = pd.Timestamp("2025-09-11T00:00:00Z")
STEPS = ("bbmetrics", "bbmetrics_nodensity")
DENSITY_COLUMNS = ["numbees0", "numbees1", "numbees2"]
INVENTED_HIST_SHAPE = (42, 24)
FEATURE_SOURCE = Path(bb_mosaic.__file__).resolve().parent / (
    "bbmetrics_five_minute.py"
)


def public_names(module) -> set[str]:
    """The functions and classes that *module* defines, without an underscore."""
    return {
        name
        for name, value in vars(module).items()
        if not name.startswith("_")
        and (inspect.isfunction(value) or inspect.isclass(value))
        and value.__module__ == module.__name__
    }


def public_constants(module) -> set[str]:
    return {
        name for name in vars(module) if name.isupper() and not name.startswith("_")
    }


def recipe_params(run, step: str) -> dict:
    recipe = json.loads(run.recipe.read_text())
    return next(s for s in recipe["steps"] if s["id"] == step)["params"]


def direct_product(run, step: str, **overrides) -> pd.DataFrame:
    """Run BB Metrics directly with the parameters that *step* of the recipe carries."""
    defaults = bbmetrics_five_minute.BBMetricsFiveMinute.Params().model_dump()
    params = {**defaults, **recipe_params(run, step), **overrides}
    return parity.direct_product(
        run.stage,
        run.work / "direct" / step,
        params["density"],
        params["period"],
        params["min_track_seconds"],
        params.get("min_num_detections"),
    )


def converted_tracks(run) -> pd.DataFrame:
    """Every converted track row of the dataset, entry by entry."""
    from mosaic.core.dataset import open_dataset
    from mosaic.core.pipeline.tracks_index import read_tracks_index

    ds = open_dataset(run.manifest)
    index = read_tracks_index(ds)
    frames = [
        ds.load_tracks(group, sequence, auto_convert=False)
        for group, sequence in zip(index["group"], index["sequence"])
    ]
    return pd.concat(frames, ignore_index=True)


def product(run, step: str) -> pd.DataFrame:
    return results.step_result(run.manifest, run.recipe, step)[0]


@pytest.fixture(scope="module")
def products(product_run) -> dict[str, pd.DataFrame]:
    return {step: product(product_run, step) for step in STEPS}


@pytest.fixture(scope="module")
def directs(product_run) -> dict[str, pd.DataFrame]:
    return {step: direct_product(product_run, step) for step in STEPS}


@pytest.fixture(scope="module")
def tracks(product_run) -> pd.DataFrame:
    return converted_tracks(product_run)


def write_all_detections(root: Path) -> None:
    """Add an invented all-detections file per hour, and list it in the manifest."""
    folder = root / "metrics/alldetections"
    folder.mkdir(parents=True)
    histogram = np.arange(INVENTED_HIST_SHAPE[0] * INVENTED_HIST_SHAPE[1]).reshape(
        INVENTED_HIST_SHAPE
    )
    lines = []
    for hour in pd.date_range(
        synthetic.START, synthetic.END, freq="h", inclusive="left"
    ):
        token = hour.strftime("%Y-%m-%d %H_%M_%S+00_00")
        path = folder / f"hive_A_ts_{token}_dt_60s.pklz"
        minutes = pd.date_range(hour, periods=60, freq="min")
        with gzip.open(path, "wb") as stream:
            pickle.dump(
                {m: {"A": {"xyhist": histogram % 7 + 1.0}} for m in minutes}, stream
            )
        lines.append(f"{staging.sha256_file(path)}  {path.relative_to(root)}\n")
    with (root / "SOURCE-SHA256SUMS").open("a") as stream:
        stream.writelines(lines)


@pytest.fixture(scope="module")
def density_run(tmp_path_factory, build_product):
    root = tmp_path_factory.mktemp("density-stage")
    synthetic.write_stage(root, two_state_bees=1)
    write_all_detections(root)
    return build_product(root, "density-work")


@pytest.fixture(scope="module")
def half_hour_run(stage, tmp_path_factory, build_product):
    root = tmp_path_factory.mktemp("half-hour-stage")
    staging.repartition(stage, root, minutes=30)
    return build_product(root, "half-hour-work", "--min-num-detections", "30")


def test_bbmetrics_five_minute_exposes_its_public_names_only():
    assert public_names(bbmetrics_five_minute) == {"BBMetricsFiveMinute"}
    assert public_constants(bbmetrics_five_minute) == {"PACKAGE_COLUMNS", "KEY_COLUMNS"}


def test_build_exposes_its_public_names_only():
    assert public_names(build) == {
        "definition_source",
        "definition_slug",
        "verify_stage",
        "build_dataset",
        "product_recipe",
        "provenance",
        "main",
    }
    assert not public_constants(build)


def test_parity_exposes_its_public_names_only():
    assert public_names(parity) == {"direct_product", "compare"}
    assert not public_constants(parity)


def test_results_exposes_its_public_names_only():
    assert public_names(results) == {"plan", "step_result", "step_files", "run_mosaic"}
    assert not public_constants(results)


def test_the_feature_keeps_its_name_version_and_params():
    feature = bbmetrics_five_minute.BBMetricsFiveMinute
    assert (feature.name, feature.version) == ("bbmetrics-five-minute", "0.1")
    defaults = feature.Params()
    assert (defaults.period, defaults.min_track_seconds, defaults.density) == (
        PERIOD,
        5.0,
        True,
    )
    assert defaults.min_num_detections is None
    assert defaults.origin == ""


def test_the_feature_refuses_a_blank_origin():
    feature = bbmetrics_five_minute.BBMetricsFiveMinute()
    frame = pd.DataFrame({"group": ["hiveA"], "sequence": ["2025-09-10T20_00"]})
    with pytest.raises(ValueError, match="origin"):
        feature.apply(frame)


@pytest.mark.parametrize(
    ("param", "installed"),
    [
        ("package_tree_sha256", lambda: fingerprint.package_fingerprint()[1]),
        ("adapter_sha256", lambda: fingerprint.adapter_fingerprint()[1]),
    ],
)
def test_the_feature_refuses_a_recorded_fingerprint_that_differs(param, installed):
    recorded = "0" * 64
    feature = bbmetrics_five_minute.BBMetricsFiveMinute(
        params={"origin": "2025-09-10T00:00:00Z", param: recorded}
    )
    frame = pd.DataFrame({"group": ["hiveA"], "sequence": ["2025-09-10T20_00"]})
    with pytest.raises(ValueError) as refusal:
        feature.apply(frame)
    assert installed() in str(refusal.value)
    assert recorded in str(refusal.value)


@pytest.mark.parametrize("param", ["package_tree_sha256", "adapter_sha256"])
def test_a_recipe_with_another_fingerprint_fails_every_entry(
    param, stage, build_product, mosaic_cli
):
    run = build_product(stage, "fingerprint-work", run_recipe=False)
    recipe = json.loads(run.recipe.read_text())
    step = next(s for s in recipe["steps"] if s["id"] == "bbmetrics")
    installed = step["params"][param]
    step["params"][param] = "f" * 64
    changed = run.work / "recipes" / "changed.json"
    changed.write_text(json.dumps(recipe))
    done = mosaic_cli(
        run.work, "pipeline", "run", "-m", str(run.manifest), "--recipe", f"@{changed}"
    )
    output = done.stdout + done.stderr
    assert done.returncode != 0
    assert "AllEntriesFailed" in output
    assert installed in output


def test_the_dataset_has_one_continuous_group_and_the_converter_as_its_source(
    product_run,
):
    from mosaic.core.dataset import open_dataset

    ds = open_dataset(product_run.manifest)
    assert ds.continuous_groups == ("hiveA",)
    convert = json.loads(product_run.recipe.read_text())["steps"][0]
    assert convert["params"]["source_format"] == "bb_metrics__hive_hour"


@pytest.mark.parametrize("step", STEPS)
def test_the_product_equals_the_direct_run_exactly(step, products, directs):
    report = parity.compare(products[step], directs[step], 0.0)
    assert report["rows_mosaic"] == report["rows_direct"] > 0
    assert report["keys_equal"]
    expected = set(directs[step].columns) - {"bee_id", "timestamp_start", "hive"}
    assert set(report["columns"]) == expected
    assert all(
        c["nan_mask_equal"] for c in report["columns"].values() if "nan_mask_equal" in c
    )
    assert report["all_within_tolerance"]


def test_num_detections_equals_the_raw_count_in_every_row_that_has_tracks(products):
    rows = products["bbmetrics"]
    assert len(rows) > 0
    counted = rows[rows["tracks_count"].notna()]
    assert (counted["num_detections"] == counted["tracks_count"]).all()
    uncounted = rows[rows["tracks_count"].isna()]
    assert set(uncounted["bee_id"]) == {113}
    assert len(uncounted) == 2


def test_the_stage_without_all_detections_gives_no_density(product_run, products):
    assert not (product_run.stage / "metrics/alldetections").exists()
    for step in STEPS:
        assert products[step][DENSITY_COLUMNS].isna().all(axis=None)


def test_invented_all_detections_give_density_only_to_the_step_that_asks(density_run):
    with_density = product(density_run, "bbmetrics")
    without = product(density_run, "bbmetrics_nodensity")
    assert len(with_density) > 0
    assert np.isfinite(with_density[DENSITY_COLUMNS].to_numpy()).all()
    assert without[DENSITY_COLUMNS].isna().all(axis=None)
    for step, rows in (("bbmetrics", with_density), ("bbmetrics_nodensity", without)):
        report = parity.compare(rows, direct_product(density_run, step), 0.0)
        assert report["keys_equal"]
        assert report["all_within_tolerance"]


def test_a_bee_below_the_gate_has_no_row(products, tracks):
    assert (tracks["bee_id"] == 114).sum() == 10
    assert not (products["bbmetrics"]["bee_id"] == 114).any()


def test_a_detection_on_a_bin_edge_counts_in_the_later_bin(tracks):
    edge = tracks[
        (tracks["bee_id"] == 111)
        & (tracks["timestamp_ns"] == pd.Timestamp("2025-09-10T23:00:00Z").value)
    ]
    assert len(edge) == 1
    bin_start = 23 * 3600.0
    assert np.floor(edge["time"].iloc[0] / PERIOD_SECONDS) * PERIOD_SECONDS == bin_start


def test_a_reused_barcode_is_a_new_individual_after_midnight(products):
    rows = products["bbmetrics"]
    rows = rows[rows["bee_id"] == 115]
    start = pd.to_datetime(rows["timestamp_start"], utc=True)
    before, after = rows[start < MIDNIGHT]["id"], rows[start >= MIDNIGHT]["id"]
    assert len(before) > 0
    assert len(after) > 0
    assert before.nunique() == 1
    assert after.nunique() == 1
    assert before.iloc[0] != after.iloc[0]


def test_an_untagged_barcode_keeps_its_number(products, tracks):
    rows = products["bbmetrics"]
    rows = rows[rows["bee_id"] == 300]
    assert len(rows) > 0
    assert (rows["id"] == 300).all()
    assert (tracks[tracks["bee_id"] == 300]["uid_resolved"] == 0).all()


def test_equal_timestamp_rows_of_one_barcode_are_gone_from_the_tracks(
    product_run, products, tracks
):
    staged = pd.concat(
        pd.read_parquet(path)
        for path in (product_run.stage / "trajectory_data").glob(
            "Cam_*_2025-09-10T21_00_00Z*"
        )
    )
    assert (staged["bee_id"] == 113).any()
    assert not (tracks["bee_id"] == 113).any()
    assert (products["bbmetrics"]["bee_id"] == 113).sum() == 2


def test_a_half_hour_cut_gives_the_same_product_as_the_hour_files(stage, half_hour_run):
    assert len(
        list((half_hour_run.stage / "trajectory_data").glob("Cam_0_*"))
    ) == 2 * len(list((stage / "trajectory_data").glob("Cam_0_*")))
    hour_files = parity.direct_product(
        stage, half_hour_run.work / "hour-direct", True, PERIOD, 5.0, 30
    )
    half = product(half_hour_run, "bbmetrics")
    report = parity.compare(half, hour_files, 0.0)
    assert report["rows_mosaic"] == report["rows_direct"] > 0
    assert report["keys_equal"]
    assert report["all_within_tolerance"]


def test_compare_reports_a_changed_value_a_changed_mask_and_changed_keys():
    reference = pd.DataFrame(
        {
            "hive": "A",
            "bee_id": [1, 2],
            "timestamp_start": pd.to_datetime(["2025-09-10T20:00Z"] * 2),
            "speed_median": [1.0, np.nan],
            "num_detections": [30, 31],
            "tracks_count": [30, 31],
        }
    )
    assert parity.compare(reference, reference, 0.0)["all_within_tolerance"]
    shifted = reference.assign(speed_median=[1.5, np.nan])
    report = parity.compare(shifted, reference, 0.0)
    assert not report["all_within_tolerance"]
    assert report["columns"]["speed_median"]["max_abs_diff"] == 0.5
    assert parity.compare(shifted, reference, 0.5)["all_within_tolerance"]
    masked = reference.assign(speed_median=[1.0, 2.0])
    report = parity.compare(masked, reference, 0.0)
    assert not report["columns"]["speed_median"]["nan_mask_equal"]
    assert not report["all_within_tolerance"]
    assert parity.compare(reference, reference, 0.0)[
        "num_detections_equal_tracks_count"
    ]
    counted = reference.assign(tracks_count=[30, 99])
    assert not parity.compare(counted, reference, 0.0)[
        "num_detections_equal_tracks_count"
    ]
    fewer = parity.compare(reference.iloc[:1], reference, 0.0)
    assert not fewer["keys_equal"]
    assert fewer["only_direct"] == 1


def test_the_shipped_source_names_the_slug_and_the_stored_definition(product_run):
    from mosaic.core.dataset import open_dataset
    from mosaic.core.pipeline.definitions.store import DEFINITIONS_ROOT

    source = build.definition_source()
    assert source == FEATURE_SOURCE.read_bytes()
    assert build.definition_slug() == (
        f"def:bbmetrics-five-minute@{hashlib.sha256(source).hexdigest()}"
    )
    root = open_dataset(product_run.manifest).get_root(DEFINITIONS_ROOT)
    stored = list((root / "bbmetrics-five-minute").glob("*.py"))
    assert [p.read_bytes() for p in stored] == [source]
    steps = json.loads(product_run.recipe.read_text())["steps"]
    assert {s["feature"] for s in steps[1:]} == {build.definition_slug()}


def test_the_recipe_records_both_fingerprints_and_the_origin(product_run):
    params = recipe_params(product_run, "bbmetrics")
    assert params["package_tree_sha256"] == fingerprint.package_fingerprint()[1]
    assert params["adapter_sha256"] == fingerprint.adapter_fingerprint()[1]
    assert params["origin"] == "2025-09-10T00:00:00Z"
    assert params["density"] is True
    assert recipe_params(product_run, "bbmetrics_nodensity")["density"] is False
    assert "min_num_detections" not in params


def test_the_recipe_and_the_provenance_refuse_a_blank_origin(stage, tmp_path):
    with pytest.raises(ValueError, match="origin"):
        build.product_recipe(stage, tmp_path, "")
    with pytest.raises(ValueError, match="origin"):
        build.provenance(stage, tmp_path, " ")


def test_the_recipe_carries_the_gate_when_one_is_given(stage, tmp_path):
    recipe = build.product_recipe(
        stage, tmp_path, ORIGIN.isoformat(), min_num_detections=30
    )
    assert [s["params"]["min_num_detections"] for s in recipe["steps"][1:]] == [30, 30]


def test_the_provenance_records_the_digests_and_the_mosaic_version(product_run):
    provenance = json.loads((product_run.work / "provenance.json").read_text())
    assert (
        provenance["definition_sha256"]
        == hashlib.sha256(build.definition_source()).hexdigest()
    )
    assert provenance["package_tree_sha256"] == fingerprint.package_fingerprint()[1]
    assert provenance["adapter_sha256"] == fingerprint.adapter_fingerprint()[1]
    assert provenance["mosaic_version"]


def fake_mosaic(monkeypatch, returncode: int, stderr: str) -> None:
    """Make ``python -m mosaic`` finish with the given status and standard error."""

    def run(command, **options):
        return subprocess.CompletedProcess(command, returncode, "", stderr)

    monkeypatch.setattr(results.subprocess, "run", run)


def test_a_successful_mosaic_step_passes_its_error_output_through(
    monkeypatch, tmp_path, capsys
):
    fake_mosaic(monkeypatch, 0, "warning: a source is empty\n")
    done = results.run_mosaic(["scan", "-m", "dataset.yaml"], tmp_path)
    assert done.returncode == 0
    assert capsys.readouterr().err == "warning: a source is empty\n"


def test_a_failed_mosaic_step_raises_with_its_error_output(
    monkeypatch, tmp_path, capsys
):
    fake_mosaic(monkeypatch, 2, "error: no such source\n")
    with pytest.raises(RuntimeError, match="exited with 2:\nerror: no such source"):
        results.run_mosaic(["scan", "-m", "dataset.yaml"], tmp_path)
    assert capsys.readouterr().err == ""


def test_an_unchecked_mosaic_step_returns_its_error_output_without_echoing_it(
    monkeypatch, tmp_path, capsys
):
    fake_mosaic(monkeypatch, 1, "error: refused\n")
    done = results.run_mosaic(["pipeline", "run"], tmp_path, capture=True, check=False)
    assert (done.returncode, done.stderr) == (1, "error: refused\n")
    assert capsys.readouterr().err == ""


def git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *arguments],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def provenance_at(monkeypatch, root: Path, stage: Path, work: Path) -> dict:
    """Return the provenance of a build whose installed package sits at *root*."""
    monkeypatch.setattr(fingerprint, "package_fingerprint", lambda: (root, "a" * 64))
    return build.provenance(stage, work, ORIGIN.isoformat())


def test_the_provenance_records_the_commit_of_a_checkout(stage, tmp_path):
    root = Path(bb_metrics.__file__).resolve().parent
    if not (root / ".git").exists():
        pytest.skip("bb_metrics is not installed from a git checkout")
    record = build.provenance(stage, tmp_path, ORIGIN.isoformat())
    assert record["bb_metrics_commit"] == git(root, "rev-parse", "HEAD")
    assert record["bb_metrics_dirty"] == bool(git(root, "status", "--porcelain"))


def test_a_commit_file_beside_the_package_names_the_commit(
    stage, tmp_path, monkeypatch
):
    root = tmp_path / "package"
    root.mkdir()
    (root / "COMMIT").write_text("0123abc\n")
    record = provenance_at(monkeypatch, root, stage, tmp_path)
    assert record["bb_metrics_commit"] == "0123abc"
    assert "bb_metrics_dirty" not in record


def commit_one_file(root: Path) -> str:
    """Make *root* a git repository with one commit, and return that commit."""
    root.mkdir(parents=True, exist_ok=True)
    git(root, "init", "-q")
    (root / "module.py").write_text("x = 1\n")
    git(root, "add", "module.py")
    git(
        root,
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "-m",
        "initial",
    )
    return git(root, "rev-parse", "HEAD")


def test_a_commit_file_wins_over_a_checkout(stage, tmp_path, monkeypatch):
    root = tmp_path / "package"
    head = commit_one_file(root)
    (root / "COMMIT").write_text("0123abc\n")
    record = provenance_at(monkeypatch, root, stage, tmp_path)
    assert record["bb_metrics_commit"] == "0123abc" != head
    assert "bb_metrics_dirty" not in record


def test_a_package_in_a_checkout_of_its_own_records_that_commit(
    stage, tmp_path, monkeypatch
):
    root = tmp_path / "package"
    head = commit_one_file(root)
    record = provenance_at(monkeypatch, root, stage, tmp_path)
    assert record["bb_metrics_commit"] == head
    assert record["bb_metrics_dirty"] is False
    (root / "module.py").write_text("x = 2\n")
    record = provenance_at(monkeypatch, root, stage, tmp_path)
    assert record["bb_metrics_dirty"] is True


def test_a_package_inside_another_checkout_records_no_commit(
    stage, tmp_path, monkeypatch
):
    commit_one_file(tmp_path)
    root = tmp_path / "site-packages" / "bb_metrics"
    root.mkdir(parents=True)
    record = provenance_at(monkeypatch, root, stage, tmp_path)
    assert "bb_metrics_commit" not in record
    assert "bb_metrics_dirty" not in record


def test_a_package_without_a_commit_records_none(stage, tmp_path, monkeypatch):
    root = tmp_path / "package"
    root.mkdir()
    record = provenance_at(monkeypatch, root, stage, tmp_path / "work")
    assert "bb_metrics_commit" not in record


def test_the_commit_file_is_in_no_fingerprint():
    assert "COMMIT" not in fingerprint.METRIC_FILES
    assert "COMMIT" not in fingerprint.ADAPTER_FILES


def test_the_provenance_records_no_mosaic_version_when_there_is_no_distribution(
    stage, tmp_path, monkeypatch
):
    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    record = build.provenance(stage, tmp_path, ORIGIN.isoformat())
    assert record["mosaic_version"] is None


def test_the_build_requires_an_origin(stage, tmp_path):
    with pytest.raises(SystemExit):
        build.main(["--stage", str(stage), "--work", str(tmp_path)])


def test_a_stage_whose_file_differs_from_its_manifest_is_refused(tmp_path):
    root = tmp_path / "stage"
    synthetic.write_stage(root, two_state_bees=0)
    build.verify_stage(root)
    target = next((root / "trajectory_data").glob("Cam_0_*"))
    with target.open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match=target.name):
        build.verify_stage(root)
