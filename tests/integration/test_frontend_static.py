"""Frontend static checks — tolerant while the UI is being rewritten.

Hard requirements: file exists, has aria labels, no external http(s)
resources (no CDN). Sidebar markup is checked only if present; its
absence is noted, not failed (another agent owns the UI rewrite).
"""
import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import ROOT, run_tests

STATIC = ROOT / "src" / "ocientai" / "static" / "index.html"


def _html():
    assert STATIC.exists(), f"frontend missing: {STATIC}"
    return STATIC.read_text(errors="replace")


def test_frontend_exists_and_is_html():
    html = _html()
    assert "<html" in html.lower() and "</html>" in html.lower()
    assert "<title>" in html.lower()


def test_frontend_has_aria_labels():
    html = _html()
    labels = re.findall(r'aria-label\s*=\s*"[^"]+"', html)
    assert len(labels) >= 3, f"expected aria labels, found {labels}"
    assert 'lang=' in html  # document language declared


def test_frontend_no_external_resources_or_cdn():
    html = _html()
    external = re.findall(
        r'<(?:script|link|img|iframe)[^>]+(?:src|href)\s*=\s*"(https?:)?//[^"]+"',
        html, re.I)
    assert external == [], f"external resources (CDN) found: {external}"
    for cdn in ("cdn.jsdelivr", "unpkg.com", "cdnjs", "googleapis.com",
                "cdn.tailwindcss"):
        assert cdn not in html, f"CDN reference found: {cdn}"


def test_frontend_sidebar_if_present():
    html = _html()
    if "sidebar" not in html.lower():
        print("note: sidebar markup not present yet (UI rewrite in progress); "
              "skipping sidebar id/aria checks")
        return
    tag = re.search(r'<\w+[^>]*id\s*=\s*"[^"]*sidebar[^"]*"[^>]*>', html, re.I)
    assert tag, "sidebar present but no element with a sidebar id"
    assert "aria-label" in tag.group(0) or \
        "aria-label" in html[tag.start():tag.start() + 4000], \
        "sidebar element/region has no aria-label"


def test_frontend_talks_to_local_api():
    html = _html()
    assert "/api/" in html  # wired to the OcientAI API, not a mock page


if __name__ == "__main__":
    run_tests(globals())
