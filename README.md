# HoopsLab

Quantitative NBA Regular Season & Playoffs prediction engine, Best-of-7 series & Play-In Monte Carlo simulator, 48-minute live in-game win probability tracker, and Kalshi `KXNBAGAME`/`KXNBA` pre-tip steam monitor.

## Stack

| Layer | Host | URL / Port |
| --- | --- | --- |
| **Web Frontend** (React 19 + Vite + Tailwind v4) | Vercel | `https://hoopslab.taajcheema.com` |
| **ML & Simulation API** (FastAPI + Pure-JSON Models) | HF Spaces / Render Docker | Port `7860` (local dev `:8001` / UI `:5174`) |
| **Daily Snapshots & Pre-Tip Steam Cron** | GitHub Actions | `daily-collect.yml` & `steam-monitor.yml` |

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python pipelines/backfill_nba_history.py --seasons 2018-2027
python ml/train_regseason.py
python ml/train_playoffs_and_live.py
./scripts/run_local.sh --dev
```
