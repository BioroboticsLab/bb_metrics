# Copyright (c) 2026 jacobdavidson
# SPDX-License-Identifier: MIT
"""The synthetic hive staged, built into a dataset and run once for the session."""

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import pytest

ORIGIN = "2025-09-10T00:00:00Z"
TWO_STATE_BEES = 4


class Run(NamedTuple):
    """A built dataset and the product recipe that was written beside it."""

    stage: Path
    work: Path
    manifest: Path
    recipe: Path


@pytest.fixture(scope="session")
def mosaic_cli() -> Callable[..., subprocess.CompletedProcess[str]]:
    """Run ``python -m mosaic`` in a work folder and return the finished process."""
    from bb_metrics.mosaic import results

    def run(work: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
        return results.run_mosaic(list(arguments), work, capture=True, check=False)

    return run


@pytest.fixture(scope="session")
def build_product(tmp_path_factory, mosaic_cli) -> Callable[..., Run]:
    """Build a dataset over a stage with ``build`` and optionally run its recipe."""

    def build_over(
        stage: Path, name: str, *options: str, run_recipe: bool = True
    ) -> Run:
        from bb_metrics.mosaic import build

        work = tmp_path_factory.mktemp(name)
        build.main(
            ["--stage", str(stage), "--work", str(work), "--origin", ORIGIN, *options]
        )
        manifest = work / "dataset" / "dataset.yaml"
        recipe = work / "recipes" / "five_minute.json"
        if run_recipe:
            done = mosaic_cli(
                work,
                "pipeline",
                "run",
                "-m",
                str(manifest),
                "--recipe",
                f"@{recipe}",
                "--workers",
                "2",
                "--parallel-mode",
                "process",
            )
            assert done.returncode == 0, done.stdout + done.stderr
        return Run(stage, work, manifest, recipe)

    return build_over


@pytest.fixture(scope="session")
def stage(tmp_path_factory) -> Path:
    """The synthetic hive, staged with invented assets and no all-detections files."""
    from bb_metrics.mosaic import synthetic

    root = tmp_path_factory.mktemp("stage")
    synthetic.write_stage(root, two_state_bees=TWO_STATE_BEES)
    return root


@pytest.fixture(scope="session")
def product_run(stage, build_product) -> Run:
    """The dataset over ``stage``, with ``five_minute.json`` run once."""
    return build_product(stage, "work")
