"""Regression: installed package must ship static/index.html (Render UI bug).

Simulates an installed layout: copy only .py files plus files matched by
[tool.setuptools.package-data] patterns into a temp site-packages dir, then
assert the server's STATIC path resolves there. Without package-data the
UI 500s with internal_error while /api/health stays OK.
"""
import fnmatch
import pathlib
import shutil
import tempfile
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[2]
PKG = ROOT / "src" / "ocientai"


def _declared_patterns():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    return data["tool"]["setuptools"]["package-data"]["ocientai"]


def test_package_data_declares_static_html():
    assert any(fnmatch.fnmatch("static/index.html", p)
               for p in _declared_patterns())


def test_manifest_includes_static():
    manifest = (ROOT / "MANIFEST.in").read_text()
    assert "src/ocientai/static" in manifest


def test_installed_layout_contains_static_index():
    patterns = _declared_patterns()
    with tempfile.TemporaryDirectory() as tmp:
        dest = pathlib.Path(tmp) / "ocientai"
        for src in PKG.rglob("*"):
            if src.is_dir() or "__pycache__" in src.parts:
                continue
            rel = src.relative_to(PKG).as_posix()
            if src.suffix == ".py" or any(
                    fnmatch.fnmatch(rel, p) for p in patterns):
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, target)
        static = dest / "static" / "index.html"
        assert static.is_file(), "static/index.html missing from installed layout"
        assert "OcientAI" in static.read_text(errors="ignore")


if __name__ == "__main__":
    test_package_data_declares_static_html()
    test_manifest_includes_static()
    test_installed_layout_contains_static_index()
    print("packaging static tests passed")
