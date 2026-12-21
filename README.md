---
title: HoopsLab API
emoji: 🏀
colorFrom: gray
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# HoopsLab

Quantitative NBA Regular Season & Playoffs prediction engine, Best-of-7 series & Play-In Monte Carlo simulator, 48-minute live in-game win probability tracker, and Kalshi `KXNBAGAME`/`KXNBA` pre-tip steam monitor.

## Stack

| Layer | Host | URL / Port |
| --- | --- | --- |
| **Web Frontend** (React 19 + Vite + Tailwind v4) | Vercel | `https://hoopslab.taajcheema.com` |
| **ML & Simulation API** (FastAPI + Pure-JSON Models) | Hugging Face Spaces (Free 16 GB Docker) | Port `7860` (local dev `:8001` / UI `:5174`) |
| **Daily Snapshots & Pre-Tip Steam Cron** | GitHub Actions | `daily-collect.yml` & `steam-monitor.yml` |

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./scripts/run_local.sh --dev
```

## Production Deployment (Zero-Cost Public Stack)

1. **GitHub:** Push `main` to `https://github.com/taajcheema/hoopslab` (activates `daily-collect.yml` & `steam-monitor.yml`).
2. **Hugging Face Spaces (Docker SDK, Free 16 GB):** Create Space `hoopslab-api`, push via `git remote add hf https://huggingface.co/spaces/<your-hf-user>/hoopslab-api && git push hf main`, set Space variable `CORS_ORIGINS=https://hoopslab.taajcheema.com`.
3. **Vercel + Porkbun:** Import `taajcheema/hoopslab` with Root Directory `ui`, set `VITE_API_URL=https://<your-hf-user>-hoopslab-api.hf.space`, attach domain `hoopslab.taajcheema.com`, and add Porkbun CNAME `hoopslab -> cname.vercel-dns.com`.
4. **GitHub Actions Secret:** Set `HF_SPACE_URL=https://<your-hf-user>-hoopslab-api.hf.space` (and optional `HF_TOKEN` + `HF_SPACE_REPO`) to keep the Space warm and synced daily.
