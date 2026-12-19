"""Generate API.md from route tables in src/ocientai/api/server.py."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / "src/ocientai/api/server.py").read_text()
get_section = source.split("def _get_routes")[1].split("def _post")[0]
post_section = source.split("def _post_routes")[1].split("def do_POST")[0]
routes = sorted(set(re.findall(r'"(/api/[^"]+|/metrics|/)"\s*:', get_section)))
posts = sorted(set(re.findall(r'"(/api/[^"]+)"\s*:', post_section)))
lines = ["# OcientAI API reference (generated)",
         "",
         "Regenerate: `python3 tools/generate_api_docs.py`.",
         "Tenant isolation: send `X-Tenant-Id` + `X-Tenant-Key` headers;",
         "wrong/missing key for a non-default tenant returns 403.",
         "", "## GET endpoints", ""]
lines += [f"- `GET {route}`" for route in routes]
lines += ["", "## POST endpoints (path-matched)", ""]
lines += [f"- `POST {route}`" for route in posts] or ["- (see server.py)"]
lines += ["", "Key endpoints: `/api/chat` (ask), `/api/run/*` "
          "(metadata/glossary/all), `/api/accuracy`, `/api/usage`, "
          "`/api/tenant-metrics` (usage+accuracy+questions per tenant), "
          "`/api/ui-config` (config/ui.toml text), `/metrics` "
          "(Prometheus text).", ""]
(ROOT / "API.md").write_text("\n".join(lines))
print(f"API.md: {len(routes)} GET routes, {len(posts)} POST routes")
