#!/usr/bin/env bash
set -euo pipefail

# Exact wall-clock local sync runner invoked by macOS LaunchAgent (zero 4-6h GHA lag!).
# Refreshes today's ESPN/DK lines, Kalshi orderbooks, pre-tip freeze, Auto-Paper Bot,
# and BET-tier alerts at exact PT times, then safely pushes ONLY data/ snapshot updates.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${REPO_DIR}/.venv/bin/python"
MODE="${1:-pretip}"  # morning | pretip

cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/api"
export GIT_TERMINAL_PROMPT=0

# Sync remote data commits first ONLY when no code files have uncommitted edits
CODE_DIRTY="$(git status --porcelain -- api ml pipelines ui tests backtest scripts .github || true)"
if [ -z "${CODE_DIRTY}" ]; then
  git pull --rebase --autostash origin main >/dev/null 2>&1 || true
fi

if [ "${MODE}" = "morning" ]; then
  "${PY}" pipelines/collect_daily.py --season 2027 --refresh-sdv --freeze-pretip || true
  "${PY}" pipelines/grade_pretip.py --season 2027 || true
else
  "${PY}" pipelines/collect_daily.py --season 2027 --freeze-pretip || true
fi

"${PY}" pipelines/steam_monitor.py --snapshot || true
"${PY}" pipelines/auto_paper_trader.py --mode run --season 2027 || true

if [ "${MODE}" = "morning" ]; then
  "${PY}" pipelines/bet_alert_agent.py --mode morning-recap || true
else
  "${PY}" pipelines/bet_alert_agent.py --mode pretip || true
fi

# Commit & push ONLY generated data/ files (never stage working code edits!)
if [ -z "${CODE_DIRTY}" ]; then
  for p in \
    data/snapshots/2027/ \
    data/local_team_stats.json \
    data/logs/live_pretip_grades.jsonl \
    data/logs/live_pretip_summary.json \
    data/logs/paper_trades_2027.jsonl \
    data/logs/paper_trades_summary.json; do
    [ -e "$p" ] && git add "$p"
  done
  if ! git diff --cached --quiet; then
    git commit -m "chore(exact-sync): 2027 NBA exact-time ${MODE} freeze & auto-paper ($(date -u +%Y-%m-%dT%H:%MZ))" >/dev/null 2>&1 || true
    git pull --rebase --autostash origin main >/dev/null 2>&1 || true
    git push origin main >/dev/null 2>&1 || true
  fi
fi
