"""Regression: v1.7 ui-config edit put ';' inside jobs=[...] array literal,
killing the whole script so askForm submit handler never attached and the
form navigated to /? clearing the question. Guard script parse + wiring."""
import pathlib, re, shutil, subprocess, tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
COPIES = ["src/ocientai/static/index.html", "index.html", "docs/index.html"]

def scripts(html):
    return re.findall(r"<script[^>]*>(.*?)</script>", html, re.S)

def test_all_ui_copies_script_parses_and_ask_wired():
    node = shutil.which("node")
    for rel in COPIES:
        html = (ROOT / rel).read_text()
        assert '<form id="askForm">' in html, rel
        assert "$('askForm').addEventListener('submit'" in html, rel
        assert "e.preventDefault();ask();" in html, rel
        # the exact v1.7 breakage pattern
        assert "}).catch(()=>{});api('/api/health')" not in html, rel
        if node:
            for src in scripts(html):
                with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as t:
                    t.write(src); path = t.name
                r = subprocess.run([node, "--check", path], capture_output=True, text=True)
                assert r.returncode == 0, (rel, r.stderr[:400])

if __name__ == "__main__":
    test_all_ui_copies_script_parses_and_ask_wired()
    print("ok")
