# Copyright (c) 2026 jacobdavidson
# SPDX-License-Identifier: MIT
"""The fingerprints cover the files that compute the five-minute product."""

import ast
import hashlib
import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("mosaic.core.track_converter")

import bb_metrics
from bb_metrics import mosaic as bb_mosaic
from bb_metrics.mosaic import fingerprint

ROOT = Path(bb_metrics.__file__).resolve().parent
ADAPTER_ROOT = Path(bb_mosaic.__file__).resolve().parent
FEATURE_SOURCE = "bbmetrics_five_minute.py"
EXTRA_FILES = ("config/label_classes.json",)


def _module_file(root: Path, parts: tuple[str, ...]) -> str | None:
    """Return the root-relative file of a module path inside the package, if any."""
    if not parts:
        return "__init__.py"
    as_file = "/".join(parts) + ".py"
    as_package = "/".join(parts) + "/__init__.py"
    for candidate in (as_file, as_package):
        if (root / candidate).is_file():
            return candidate
    return None


def _imports_in(
    root: Path, tree: ast.AST, here: tuple[str, ...], *, relative: bool = True
) -> set[str]:
    """Files of the package that a parsed source imports, outside ``bb_metrics.mosaic``.

    Args:
        root: The package folder that imports resolve against.
        tree: The parsed source.
        here: The package-relative folder of the source, for a relative import.
        relative: Whether a relative import names a file under ``root``. A source
            outside the package passes ``False`` and its relative imports are skipped.
    """
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = tuple(alias.name.split("."))
                if parts[0] == "bb_metrics" and parts[1:2] != ("mosaic",):
                    target = _module_file(root, parts[1:])
                    if target:
                        found.add(target)
        elif isinstance(node, ast.ImportFrom):
            module = tuple(node.module.split(".")) if node.module else ()
            if node.level:
                if not relative:
                    continue
                parts = here[: len(here) - (node.level - 1)] + module
            elif module and module[0] == "bb_metrics":
                parts = module[1:]
            else:
                continue
            if parts[:1] == ("mosaic",):
                continue
            target = _module_file(root, parts)
            if target:
                found.add(target)
            for alias in node.names:
                named = parts + (alias.name,)
                if named[:1] == ("mosaic",):
                    continue
                submodule = _module_file(root, named)
                if submodule:
                    found.add(submodule)
    return found


def _imports_of(root: Path, relative: str) -> set[str]:
    """Files of the package that a source file imports, at any depth of the tree."""
    tree = ast.parse((root / relative).read_text(encoding="utf-8"))
    return _imports_in(root, tree, Path(relative).parent.parts)


def _entry_files(root: Path) -> set[str]:
    """Files of the package that the feature source and the adapter files import.

    The adapter files are ``fingerprint.ADAPTER_FILES``. Imports of ``bb_metrics.mosaic``
    and relative imports inside it are no entries.
    """
    entries: set[str] = set()
    for name in (FEATURE_SOURCE, *fingerprint.ADAPTER_FILES):
        tree = ast.parse((ADAPTER_ROOT / name).read_text(encoding="utf-8"))
        entries |= _imports_in(root, tree, (), relative=False)
    return entries


def _closure(root: Path) -> set[str]:
    seen: set[str] = set()
    pending = list(_entry_files(root))
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        pending.extend(_imports_of(root, current) - seen)
    return seen


def _copy_listed(destination: Path) -> Path:
    for relative in fingerprint.METRIC_FILES:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    return destination


def test_metric_files_equal_the_import_closure():
    assert set(fingerprint.METRIC_FILES) == _closure(ROOT) | set(EXTRA_FILES)


def test_metric_files_are_sorted_and_unique():
    assert list(fingerprint.METRIC_FILES) == sorted(set(fingerprint.METRIC_FILES))


def test_closure_resolves_from_dot_import_to_a_submodule():
    assert "saved_output.py" in _imports_of(ROOT, "tables.py")
    assert "saved_output.py" in fingerprint.METRIC_FILES


def test_entry_files_skip_the_mosaic_subpackage_and_relative_imports(tmp_path):
    (tmp_path / "__init__.py").write_text("x = 1\n")
    (tmp_path / "other.py").write_text("y = 2\n")
    (tmp_path / "mosaic").mkdir()
    (tmp_path / "mosaic" / "__init__.py").write_text("z = 3\n")
    tree = ast.parse(
        "from bb_metrics.mosaic import adapter\n"
        "import bb_metrics.mosaic.fingerprint\n"
        "from .other import y\n"
        "from bb_metrics import other, mosaic\n"
    )
    assert _imports_in(tmp_path, tree, (), relative=False) == {
        "__init__.py",
        "other.py",
    }


def test_closure_walk_resolves_a_relative_name_to_its_file(tmp_path):
    (tmp_path / "__init__.py").write_text("x = 1\n")
    (tmp_path / "sibling.py").write_text("y = 2\n")
    (tmp_path / "user.py").write_text("def f():\n    from . import sibling\n")
    assert _imports_of(tmp_path, "user.py") == {"__init__.py", "sibling.py"}


def test_tree_digest_matches_a_hand_computed_digest(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"alpha")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_bytes(b"beta")
    files = {"sub/b.txt": tmp_path / "sub" / "b.txt", "a.txt": tmp_path / "a.txt"}
    expected = hashlib.sha256(
        json.dumps(
            {
                "a.txt": hashlib.sha256(b"alpha").hexdigest(),
                "sub/b.txt": hashlib.sha256(b"beta").hexdigest(),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    assert fingerprint.tree_digest(files) == expected


def test_tree_digest_raises_for_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        fingerprint.tree_digest({"gone.py": tmp_path / "gone.py"})


def test_package_fingerprint_names_the_root_and_digests_the_listed_files():
    root, digest = fingerprint.package_fingerprint()
    assert root == ROOT
    files = {relative: ROOT / relative for relative in fingerprint.METRIC_FILES}
    assert digest == fingerprint.tree_digest(files)


def test_package_fingerprint_ignores_files_outside_the_list(tmp_path, monkeypatch):
    package = _copy_listed(tmp_path / "package")
    monkeypatch.setattr(bb_metrics, "__file__", str(package / "__init__.py"))
    _, before = fingerprint.package_fingerprint()
    (package / "README.md").write_text("changed\n")
    (package / "tests").mkdir()
    (package / "tests" / "test_x.py").write_text("changed\n")
    (package / "plotting.py").write_text("changed\n")
    assert fingerprint.package_fingerprint() == (package, before)


def test_package_fingerprint_moves_when_a_listed_file_changes(tmp_path, monkeypatch):
    package = _copy_listed(tmp_path / "package")
    monkeypatch.setattr(bb_metrics, "__file__", str(package / "__init__.py"))
    _, before = fingerprint.package_fingerprint()
    with (package / "metricsfunctions.py").open("a") as handle:
        handle.write("\n# changed\n")
    assert fingerprint.package_fingerprint()[1] != before


def test_package_fingerprint_raises_when_a_listed_file_is_missing(
    tmp_path, monkeypatch
):
    package = _copy_listed(tmp_path / "package")
    (package / "uid.py").unlink()
    monkeypatch.setattr(bb_metrics, "__file__", str(package / "__init__.py"))
    with pytest.raises(FileNotFoundError):
        fingerprint.package_fingerprint()


def test_adapter_files_are_the_four_modules_the_feature_executes():
    assert fingerprint.ADAPTER_FILES == (
        "__init__.py",
        "adapter.py",
        "converter.py",
        "fingerprint.py",
    )
    for name in fingerprint.ADAPTER_FILES:
        assert (ADAPTER_ROOT / name).is_file()


def test_adapter_fingerprint_equals_a_hand_computed_digest():
    root, digest = fingerprint.adapter_fingerprint()
    assert root == ADAPTER_ROOT
    hashes = {
        f"mosaic/{name}": hashlib.sha256((ADAPTER_ROOT / name).read_bytes()).hexdigest()
        for name in ("__init__.py", "adapter.py", "converter.py", "fingerprint.py")
    }
    expected = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    assert digest == expected


def _copy_adapter(destination: Path) -> Path:
    destination.mkdir(parents=True)
    for name in fingerprint.ADAPTER_FILES:
        shutil.copy2(ADAPTER_ROOT / name, destination / name)
    return destination


def test_adapter_fingerprint_is_the_same_for_a_copy_of_the_files(tmp_path, monkeypatch):
    """A wheel install holds the same files in another folder, and one digest."""
    _, installed = fingerprint.adapter_fingerprint()
    copy = _copy_adapter(tmp_path / "site-packages" / "bb_metrics" / "mosaic")
    monkeypatch.setattr(bb_mosaic, "__file__", str(copy / "__init__.py"))
    assert fingerprint.adapter_fingerprint() == (copy, installed)


def test_adapter_fingerprint_ignores_the_tools_and_moves_with_a_listed_file(
    tmp_path, monkeypatch
):
    copy = _copy_adapter(tmp_path / "mosaic")
    monkeypatch.setattr(bb_mosaic, "__file__", str(copy / "__init__.py"))
    _, before = fingerprint.adapter_fingerprint()
    (copy / "stage.py").write_text("changed\n")
    (copy / "build.py").write_text("changed\n")
    assert fingerprint.adapter_fingerprint()[1] == before
    with (copy / "converter.py").open("a") as handle:
        handle.write("\n# changed\n")
    assert fingerprint.adapter_fingerprint()[1] != before


def test_adapter_fingerprint_raises_when_a_listed_file_is_missing(
    tmp_path, monkeypatch
):
    copy = _copy_adapter(tmp_path / "mosaic")
    (copy / "adapter.py").unlink()
    monkeypatch.setattr(bb_mosaic, "__file__", str(copy / "__init__.py"))
    with pytest.raises(FileNotFoundError):
        fingerprint.adapter_fingerprint()
