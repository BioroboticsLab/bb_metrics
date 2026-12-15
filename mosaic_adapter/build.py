# Copyright (c) 2026 jacobdavidson
# SPDX-License-Identifier: MIT
"""Build a mosaic dataset over a staged root and write the five-minute recipe.

``python -m bb_metrics.mosaic.build --stage STAGE --work WORK --origin ORIGIN``
makes ``WORK/dataset``, whose one tracks source is a folder of links to the
staged camera files, ``hiveA/Cam_*.parquet``, converted by ``bb_metrics__hive_hour``.
Each ``Cam_0`` file is an entry of the continuous group ``hiveA``. The command
defines the ``bbmetrics-five-minute`` feature from the shipped source, writes the
product recipe to ``WORK/recipes/five_minute.json`` and the provenance pins to
``WORK/provenance.json``. It runs nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.resources
import json
import subprocess
from pathlib import Path

import mosaic
from mosaic.core.dataset import open_dataset
from mosaic.core.pipeline.definitions.define import define_feature

from . import fingerprint
from .results import run_mosaic
from .stage import read_source_sums, sha256_file, source_sums_path

_FEATURE = "bbmetrics-five-minute"
_SOURCE_FORMAT = "bb_metrics__hive_hour"


def definition_source() -> bytes:
    """Return the bytes of the shipped ``bbmetrics-five-minute`` feature source."""
    return (
        importlib.resources.files("bb_metrics.mosaic")
        .joinpath("bbmetrics_five_minute.py")
        .read_bytes()
    )


def definition_slug() -> str:
    """Return the ``def:`` slug that names the shipped feature source by its digest."""
    return f"def:{_FEATURE}@{hashlib.sha256(definition_source()).hexdigest()}"


def verify_stage(stage: Path) -> None:
    """Check every file that the stage's checksum manifest lists.

    Args:
        stage: The staged root.

    Raises:
        ValueError: A listed file's digest differs from the manifest's.
        FileNotFoundError: The manifest or a listed file is missing.
    """
    for wanted, name in read_source_sums(stage):
        if sha256_file(stage / name) != wanted:
            raise ValueError(f"staged file differs from its manifest: {name}")


def build_dataset(
    stage: Path, work: Path, hive: str = "A", name: str | None = None
) -> Path:
    """Make the dataset over a stage, or bring an existing one up to date.

    Links the staged camera files under ``work/source``, creates the dataset and
    its tracks source when ``work/dataset`` has no manifest, scans, makes the
    hive one continuous group and defines the shipped feature.

    Args:
        stage: The staged root.
        work: The work folder. Its ``dataset`` folder holds the dataset.
        hive: The hive whose files form the group ``hive<hive>``.
        name: The dataset's name. Defaults to one built from the work folder.

    Returns:
        The path of the dataset's ``dataset.yaml``.

    Raises:
        RuntimeError: A ``python -m mosaic`` command fails.
    """
    stage, work = stage.resolve(), work.resolve()
    dataset = work / "dataset"
    manifest = dataset / "dataset.yaml"
    source = work / "source" / f"hive{hive}"
    source.mkdir(parents=True, exist_ok=True)
    for file in sorted((stage / "trajectory_data").glob("Cam_*.parquet")):
        link = source / file.name
        if not link.exists():
            link.symlink_to(file)
    if not manifest.exists():
        run_mosaic(
            ["init", str(dataset), "--name", name or f"bb_metrics {work.name}"], work
        )
        run_mosaic(
            [
                "sources",
                "add",
                "--kind",
                "tracks",
                "--id",
                "hive-hours",
                "--path",
                str(source.parent),
                "--patterns",
                "Cam_0_*.parquet",
                "--src-format",
                _SOURCE_FORMAT,
                "--group-path-pattern",
                r"^(hive[A-Z])/",
                "--sequence-path-pattern",
                r"Cam_0_(\d{4}-\d\d-\d\dT\d\d_\d\d)",
                "-m",
                str(manifest),
            ],
            work,
        )
    run_mosaic(["scan", "-m", str(manifest)], work)
    open_dataset(manifest).set_continuous_groups([f"hive{hive}"])
    define_feature(open_dataset(manifest), _FEATURE, definition_source())
    return manifest


def _settings(
    stage: Path, origin: str, hive: str, min_num_detections: int | None
) -> dict:
    """Return the params that every step of the product recipe shares."""
    if not origin.strip():
        raise ValueError(
            "origin is blank. Pass the instant that the recording axis starts at, "
            "such as '2030-01-01T00:00:00Z'."
        )
    settings = {
        "stage_root": str(stage),
        "origin": origin,
        "hive": hive,
        "files": {
            file.stem.split("_", 2)[2][:16]: str(file)
            for file in sorted((stage / "trajectory_data").glob("Cam_0_*.parquet"))
        },
        "source_manifest_sha256": sha256_file(source_sums_path(stage)),
        "package_tree_sha256": fingerprint.package_fingerprint()[1],
        "adapter_sha256": fingerprint.adapter_fingerprint()[1],
    }
    if min_num_detections is not None:
        settings["min_num_detections"] = min_num_detections
    return settings


def product_recipe(
    stage: Path,
    work: Path,
    origin: str,
    hive: str = "A",
    min_num_detections: int | None = None,
) -> dict:
    """Return the recipe of the five-minute product.

    Its steps are ``convert``, ``bbmetrics`` and ``bbmetrics_nodensity``. The two
    feature steps differ in whether they read the all-detections files, and each
    writes its BB Metrics product under ``work/bbmetrics-products``.

    Args:
        stage: The staged root.
        work: The work folder.
        origin: The instant the recording axis starts at, as an ISO 8601 UTC
            timestamp.
        hive: The hive to compute.
        min_num_detections: The detection gate, or ``None`` to derive it from the
            frame rate of each file.

    Raises:
        ValueError: *origin* is blank.
    """
    stage, work = stage.resolve(), work.resolve()
    settings = _settings(stage, origin, hive, min_num_detections)
    slug = definition_slug()
    source_digest = hashlib.sha256(definition_source()).hexdigest()
    convert = {
        "id": "convert",
        "type": "op",
        "kind": "convert-tracks",
        "params": {
            "source_format": _SOURCE_FORMAT,
            "params": {
                "origin": origin,
                "hive": hive,
                "tags_csv": str(stage / "saved_output/tags/dftags.csv"),
            },
        },
    }

    def step(step_id: str, density: bool) -> dict:
        params = dict(settings, density=density)
        key = hashlib.sha256(
            json.dumps([source_digest, params], sort_keys=True).encode()
        ).hexdigest()
        params["output"] = str(work / "bbmetrics-products" / key[:16])
        return {
            "id": step_id,
            "type": "feature",
            "feature": slug,
            "inputs": ["tracks"],
            "tracks": {"step": "convert"},
            "params": params,
        }

    return {
        "schema_version": 1,
        "name": "bb_metrics five-minute product",
        "steps": [convert, step("bbmetrics", True), step("bbmetrics_nodensity", False)],
    }


def _git(root: Path, *arguments: str) -> str | None:
    """Return the output of ``git -C root arguments``, or ``None`` when it fails."""
    try:
        done = subprocess.run(
            ["git", "-C", str(root), *arguments],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _package_commit(root: Path) -> dict[str, str | bool]:
    """Return the commit of the BB Metrics package at *root*, if it names one.

    A ``COMMIT`` file at the package root names it. Otherwise the root must be
    the top of a git work tree, whose ``HEAD`` is recorded with whether the tree
    has uncommitted changes. A package inside another repository, or outside any,
    records nothing.
    """
    commit = root / "COMMIT"
    if commit.is_file():
        return {"bb_metrics_commit": commit.read_text().strip()}
    top = _git(root, "rev-parse", "--show-toplevel")
    head = _git(root, "rev-parse", "HEAD")
    if top is None or head is None or Path(top).resolve() != root.resolve():
        return {}
    status = _git(root, "status", "--porcelain")
    return {"bb_metrics_commit": head, "bb_metrics_dirty": bool(status)}


def _mosaic_version() -> str | None:
    """Return the installed mosaic version, or ``None`` when no distribution names it."""
    try:
        return importlib.metadata.version("mosaic-behavior")
    except importlib.metadata.PackageNotFoundError:
        return None


def provenance(
    stage: Path,
    work: Path,
    origin: str,
    hive: str = "A",
    min_num_detections: int | None = None,
) -> dict:
    """Return the pins that identify the code and inputs of a build.

    Records the recipe's shared params, the digest of the feature source, a
    digest per file of this subpackage that the feature executes, the installed
    mosaic version (``None`` without a distribution) and, when a ``COMMIT`` file
    sits above the toolkit's package, its content. The BB Metrics commit comes
    from a ``COMMIT`` file at the package root, else from the git work tree that
    the package is the top of, with a ``bb_metrics_dirty`` flag; neither enters
    a fingerprint.

    Args:
        stage: The staged root.
        work: The work folder, where the products are written.
        origin: The instant the recording axis starts at.
        hive: The hive to compute.
        min_num_detections: The detection gate, or ``None``.

    Raises:
        ValueError: *origin* is blank.
    """
    stage, work = stage.resolve(), work.resolve()
    root = fingerprint.adapter_fingerprint()[0]
    record = dict(
        _settings(stage, origin, hive, min_num_detections),
        products_root=str(work / "bbmetrics-products"),
        definition_sha256=hashlib.sha256(definition_source()).hexdigest(),
        adapters={
            f"mosaic/{name}": sha256_file(root / name)
            for name in fingerprint.ADAPTER_FILES
        },
        mosaic_version=_mosaic_version(),
        **_package_commit(fingerprint.package_fingerprint()[0]),
    )
    commit = Path(mosaic.__file__).resolve().parents[2] / "COMMIT"
    if commit.is_file():
        record["mosaic_commit"] = commit.read_text().strip()
    return record


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def main(argv: list[str] | None = None) -> None:
    """Run the command line: build the dataset, then write the recipe and provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True, help="the staged root")
    parser.add_argument("--work", type=Path, required=True, help="the work folder")
    parser.add_argument(
        "--origin",
        required=True,
        help="UTC start of the recording axis, such as 2030-01-01T00:00:00Z",
    )
    parser.add_argument("--hive", default="A")
    parser.add_argument("--min-num-detections", type=int, default=None)
    parser.add_argument("--name", default=None, help="the dataset's name")
    args = parser.parse_args(argv)
    stage, work = args.stage.resolve(), args.work.resolve()
    recipe = product_recipe(
        stage, work, args.origin, args.hive, args.min_num_detections
    )
    record = provenance(stage, work, args.origin, args.hive, args.min_num_detections)
    verify_stage(stage)
    manifest = build_dataset(stage, work, args.hive, args.name)
    _write_json(work / "recipes" / "five_minute.json", recipe)
    _write_json(work / "provenance.json", record)
    print(f"dataset {manifest}")


if __name__ == "__main__":
    main()
