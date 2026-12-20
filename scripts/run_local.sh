#!/usr/bin/env bash
set -euo pipefail

# HoopsLab Local Launcher (uses :8001 / :5174 to avoid colliding with BracketLab :8000 / :5173)
#
# Usage:
#   ./scripts/run_local.sh              # Single-port production mode (SERVE_UI=true on :8001)
#   ./scripts/run_local.sh --dev        # Dev mode (FastAPI :8001 + Vite :5174 concurrently)
#   ./scripts/run_local.sh --collect    # Run daily 2027 collector first, then start server
#   ./scripts/run_local.sh --api-only   # Start FastAPI backend only (no UI build/serving)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
UI_DIR="${ROOT_DIR}/ui"
VENV_BIN="${ROOT_DIR}/.venv/bin"

HOST="${HOOPSLAB_HOST:-0.0.0.0}"
PORT="${HOOPSLAB_PORT:-8001}"
UI_PORT="${HOOPSLAB_UI_PORT:-5174}"

DEV_MODE=false
RUN_COLLECT=false
API_ONLY=false

for arg in "$@"; do
  case "$arg" in
    --dev)
      DEV_MODE=true
      ;;
    --collect)
      RUN_COLLECT=true
      ;;
    --api-only)
      API_ONLY=true
      ;;
    -h|--help)
      cat <<'EOF'
HoopsLab Local Launcher

Usage:
  ./scripts/run_local.sh [options]

Options:
  --dev       Run FastAPI (:8001) and Vite dev server (:5174) concurrently
  --api-only  Start FastAPI backend only (SERVE_UI=false)
  --collect   Run pipelines/collect_daily.py --season 2027 before starting
  -h, --help  Show this help message

Environment:
  HOOPSLAB_HOST          Bind host (default: 0.0.0.0)
  HOOPSLAB_PORT          API port (default: 8001)
  HOOPSLAB_UI_PORT       Vite dev server port (default: 5174)
  PRIVATE_ACCESS_TOKEN   Optional access token (default: empty = public)
  CORS_ORIGINS           Extra comma-separated CORS origins
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

if [[ -x "${VENV_BIN}/python3" ]]; then
  PYTHON_BIN="${VENV_BIN}/python3"
  UVICORN_BIN="${VENV_BIN}/uvicorn"
elif [[ -x "${VENV_BIN}/python" ]]; then
  PYTHON_BIN="${VENV_BIN}/python"
  UVICORN_BIN="${VENV_BIN}/uvicorn"
else
  PYTHON_BIN="$(command -v python3)"
  UVICORN_BIN="$(command -v uvicorn)"
fi

export HOOPSLAB_ROOT="${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/api${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

if [[ "${RUN_COLLECT}" == "true" ]]; then
  echo "[HoopsLab] Running daily data collector (pipelines/collect_daily.py --season 2027)..."
  (cd "${ROOT_DIR}" && "${PYTHON_BIN}" pipelines/collect_daily.py --season 2027)
fi

if [[ "${API_ONLY}" == "true" ]]; then
  export SERVE_UI=false
  echo "[HoopsLab] Starting API-only server on http://localhost:${PORT}"
  cd "${ROOT_DIR}"
  exec "${UVICORN_BIN}" api.app.main:create_app --factory --host "${HOST}" --port "${PORT}"
elif [[ "${DEV_MODE}" == "true" ]]; then
  export SERVE_UI=false
  echo "[HoopsLab] Starting DEV mode: FastAPI http://localhost:${PORT} + Vite http://localhost:${UI_PORT}"

  PIDS=()
  cleanup() {
    echo ""
    echo "[HoopsLab] Shutting down dev servers..."
    for pid in "${PIDS[@]:-}"; do
      if kill -0 "${pid}" 2>/dev/null; then
        kill "${pid}" 2>/dev/null || true
      fi
    done
    wait 2>/dev/null || true
  }
  trap cleanup INT TERM EXIT

  (
    cd "${ROOT_DIR}"
    exec "${UVICORN_BIN}" api.app.main:create_app --factory --host "${HOST}" --port "${PORT}" --reload
  ) &
  PIDS+=("$!")

  (
    cd "${UI_DIR}"
    exec npm run dev -- --host --port "${UI_PORT}"
  ) &
  PIDS+=("$!")

  wait
else
  if [[ ! -f "${UI_DIR}/dist/index.html" ]]; then
    echo "[HoopsLab] ui/dist not found — building React UI first..."
    (cd "${UI_DIR}" && npm run build)
  fi

  export SERVE_UI=true
  echo "[HoopsLab] Starting single-port server (SERVE_UI=true) on http://localhost:${PORT}"
  cd "${ROOT_DIR}"
  exec "${UVICORN_BIN}" api.app.main:create_app --factory --host "${HOST}" --port "${PORT}"
fi
