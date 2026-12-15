# Copyright (c) 2026 jacobdavidson
# SPDX-License-Identifier: MIT
"""Read the planned runs and the outputs of a recipe's steps from a dataset."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


def run_mosaic(
    arguments: list[str], cwd: Path, capture: bool = False, check: bool = True
) -> subprocess.CompletedProcess[str]:
    """Run ``python -m mosaic`` with the arguments in *cwd*.

    The working folder is the caller's, so a folder that holds a checkout of the
    toolkit never hides the installed one. Standard error is captured. A checked
    command that succeeds writes it to this process's standard error, so a
    caller's log holds what the toolkit warned about.

    Args:
        arguments: The command line after ``python -m mosaic``.
        cwd: The folder to run in.
        capture: Capture standard output instead of passing it on.
        check: Raise when the command exits with a nonzero status, and pass the
            standard error of a command that succeeds through. Without it the
            finished process is returned whatever its status, and nothing is
            written.

    Raises:
        RuntimeError: *check* is set and the command exits with a nonzero status.
            The message holds its standard error.
    """
    done = subprocess.run(
        [sys.executable, "-m", "mosaic", *arguments],
        cwd=cwd,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if check and done.returncode != 0:
        raise RuntimeError(
            f"mosaic {' '.join(arguments[:2])} exited with {done.returncode}:\n"
            f"{done.stderr}"
        )
    if check and done.stderr:
        sys.stderr.write(done.stderr)
    return done


def plan(manifest: Path, recipe: Path) -> dict:
    """Return the plan of *recipe* over the dataset at *manifest*.

    Args:
        manifest: The dataset's ``dataset.yaml``.
        recipe: The recipe file.

    Returns:
        The plan as ``pipeline plan --json`` prints it: a ``steps`` list whose
        items name a step, its run id and its storage.

    Raises:
        RuntimeError: The plan command fails.
    """
    manifest = manifest.resolve()
    done = run_mosaic(
        [
            "pipeline",
            "plan",
            "-m",
            str(manifest),
            "--recipe",
            f"@{recipe.resolve()}",
            "--json",
        ],
        cwd=manifest.parent,
        capture=True,
    )
    return json.loads(done.stdout)


def _step_rows(
    manifest: Path, recipe: Path, step_id: str
) -> tuple[pd.DataFrame, str, Path]:
    """Return the index rows of the run of *step_id*, its run id and the dataset folder."""
    dataset = manifest.resolve().parent
    info = next(s for s in plan(manifest, recipe)["steps"] if s["step"] == step_id)
    root = dataset / "features" / info["storage_name"]
    index = pd.read_csv(root / "index.csv", keep_default_na=False)
    rows = index[index["run_id"].eq(info["run_id"])].sort_values(["group", "sequence"])
    return rows, info["run_id"], dataset


def step_result(manifest: Path, recipe: Path, step_id: str) -> tuple[pd.DataFrame, str]:
    """Concatenate every output file of *step_id*'s run, in entry order.

    Returns:
        The rows and the run id.
    """
    rows, run_id, dataset = _step_rows(manifest, recipe, step_id)
    frames = [pd.read_parquet(dataset / path) for path in rows["abs_path"]]
    return pd.concat(frames, ignore_index=True), run_id


def step_files(
    manifest: Path, recipe: Path, step_id: str
) -> tuple[list[tuple[str, Path]], str]:
    """Return the ``(sequence, path)`` of each output file of *step_id*'s run, in entry order.

    Returns:
        The files and the run id.
    """
    rows, run_id, dataset = _step_rows(manifest, recipe, step_id)
    files = [
        (sequence, dataset / path)
        for sequence, path in zip(rows["sequence"], rows["abs_path"])
    ]
    return files, run_id
