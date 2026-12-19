# Laptop mode + Cloudflare Tunnel (free, real DB, full control)

Best option for your real Ocient/database work: everything runs on your
laptop (model + app + DB access), Cloudflare gives it a public HTTPS URL.
No port-forwarding, no hosting bill. The catch: your laptop must stay on.

## 1. Run the model + app locally
```bash
ollama pull qwen2.5-coder:3b
ollama serve                      # terminal 1 (or the Ollama app)
cd OcientAI && make serve         # terminal 2 -> http://localhost:8765
```

## 2. Quick tunnel (no account, URL changes every run)
```bash
# install once: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/
cloudflared tunnel --url http://localhost:8765
```
It prints a `https://<random>.trycloudflare.com` URL — share that.
Good for demos; the URL dies when you stop the command.

## 3. Named tunnel (free account, stable URL on your own domain)
```bash
cloudflared tunnel login
cloudflared tunnel create ocientai
cloudflared tunnel route dns ocientai ai.yourdomain.com
cloudflared tunnel run --url http://localhost:8765 ocientai
```

## 4. Lock it down before sharing
- Set `OA_API_KEY=<something-long>` before `make serve`; callers send
  header `X-API-Key: <key>` (the Pages UI accepts `?key=<key>` once and
  remembers it).
- Or put Cloudflare Access (free for small teams) in front of the
  hostname: Zero Trust dashboard → Access → Applications.
- Read-only DB user, always. The tunnel exposes the app, not your DB —
  keep it that way (never tunnel the database port itself).
