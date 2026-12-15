# Copyright (c) 2026 jacobdavidson
# SPDX-License-Identifier: MIT
"""BB Metrics' five-minute product as a mosaic dataset.

This subpackage holds the pieces that turn BeesBook hive-hour trajectory files
into a mosaic dataset and compute BB Metrics' per-bee five-minute measurements
inside it: the track converter, the adapter between a staged recording and the
metric code, the package fingerprints and the tools that stage and build a
dataset.

It needs the mosaic toolkit, which the optional extra installs on Python 3.13
or later. From a clone::

    pip install -e ".[mosaic]"

Without a clone::

    pip install "bb_metrics[mosaic] @ git+https://github.com/BioroboticsLab/bb_metrics"

mosaic is licensed AGPL-3.0-or-later. Using it together with this subpackage
puts the combination under the AGPL. A plain ``bb_metrics`` install does not
import this subpackage and is unaffected.
"""

try:
    import mosaic.core  # noqa: F401
except ImportError as error:
    raise ImportError(
        "bb_metrics.mosaic needs the mosaic toolkit, which is not installed. "
        "Install the extra from a clone with: pip install -e '.[mosaic]' "
        "(Python 3.13 or later)."
    ) from error
