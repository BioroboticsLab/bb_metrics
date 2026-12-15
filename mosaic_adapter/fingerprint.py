# Copyright (c) 2026 jacobdavidson
# SPDX-License-Identifier: MIT
"""Fingerprints of the code that computes the five-minute product.

A fingerprint is the SHA-256 of the JSON of ``{relative path: SHA-256 of the
file}`` with sorted keys. The package fingerprint covers the BB Metrics modules
that the feature calls, so an edit to the README, the tests, a notebook
template or an unrelated module leaves it unchanged.
"""

import hashlib
import json
from pathlib import Path

import bb_metrics
from bb_metrics import mosaic

METRIC_FILES: tuple[str, ...] = (
    "__init__.py",
    "config/__init__.py",
    "config/label_classes.json",
    "datafunctions.py",
    "metricsfunctions.py",
    "rotation.py",
    "saved_output.py",
    "tables.py",
    "uid.py",
)
"""BB Metrics files the five-minute product depends on, relative to the package.

The static import closure, within bb_metrics, of ``metricsfunctions``,
``tables``, the package ``__init__``, ``datafunctions`` and ``uid`` (function-level
imports included), plus ``config/label_classes.json``. That file is no import:
a season config reads it through ``default_label_config_path()``.
"""

ADAPTER_FILES: tuple[str, ...] = (
    "__init__.py",
    "adapter.py",
    "converter.py",
    "fingerprint.py",
)
"""Files of this subpackage that the five-minute feature executes, relative to it.

The digest keys each as ``mosaic/<file>``, so an editable install and a wheel
install give one digest. The tools that stage and build a dataset stay out: they
shape the recipe, whose params already enter the run id.
"""


def tree_digest(files: dict[str, Path]) -> str:
    """Digest a set of files by name.

    Args:
        files: Maps each name that enters the digest to the file it names.

    Returns:
        The SHA-256 hex digest of the JSON of ``{name: SHA-256 of the file}``
        with sorted keys.

    Raises:
        FileNotFoundError: A listed file is missing.
    """
    hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in files.items()
    }
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def package_fingerprint() -> tuple[Path, str]:
    """Fingerprint the imported BB Metrics package.

    Returns:
        The package root and the digest of ``METRIC_FILES`` under it.

    Raises:
        FileNotFoundError: A file of ``METRIC_FILES`` is missing from the package.
    """
    root = Path(bb_metrics.__file__).resolve().parent
    return root, tree_digest({name: root / name for name in METRIC_FILES})


def adapter_fingerprint() -> tuple[Path, str]:
    """Fingerprint the imported ``bb_metrics.mosaic`` subpackage.

    Returns:
        The subpackage's folder and the digest of ``ADAPTER_FILES`` under it,
        each keyed ``mosaic/<file>``.

    Raises:
        FileNotFoundError: A file of ``ADAPTER_FILES`` is missing from the package.
    """
    root = Path(mosaic.__file__).resolve().parent
    return root, tree_digest({f"mosaic/{name}": root / name for name in ADAPTER_FILES})
