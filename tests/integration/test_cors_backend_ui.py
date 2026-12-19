"""CORS for Pages UI -> remote backend + deploy artefacts present."""
import sys, tempfile, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests
from test_api_http import _Server

ROOT = Path(__file__).resolve().parents[2]
ORIGIN = "https://crazypraveen.github.io"


def test_cors_preflight_and_chat():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        with _Server(app) as srv:
            req = urllib.request.Request(
                f"http://127.0.0.1:{srv.port}/api/chat", method="OPTIONS",
                headers={"Origin": ORIGIN,
                         "Access-Control-Request-Method": "POST"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                assert resp.status == 204
                assert resp.headers["Access-Control-Allow-Origin"] == ORIGIN
                assert "X-API-Key" in resp.headers["Access-Control-Allow-Headers"]
            req = urllib.request.Request(
                f"http://127.0.0.1:{srv.port}/api/chat", method="POST",
                data=b'{"question": "How many customers?"}',
                headers={"Origin": ORIGIN, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                assert resp.status == 200
                assert resp.headers["Access-Control-Allow-Origin"] == ORIGIN


def test_deploy_artefacts_and_backend_ui():
    for rel in ("deploy/huggingface/README.md",
                "deploy/huggingface/Dockerfile",
                "deploy/huggingface/entrypoint.sh",
                "deploy/render.yaml", "deploy/railway.json",
                "deploy/Procfile", "deploy/cloudflare-tunnel.md"):
        assert (ROOT / rel).is_file(), rel
    hf = (ROOT / "deploy/huggingface/README.md").read_text()
    assert "sdk: docker" in hf and "app_port: 7860" in hf
    for rel in ("index.html", "docs/index.html",
                "src/ocientai/static/index.html"):
        html = (ROOT / rel).read_text()
        assert "oa-backend" in html and "BACKEND+path" in html, rel


if __name__ == "__main__":
    run_tests(globals())
