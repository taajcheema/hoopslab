#!/usr/bin/env bash
set -euo pipefail

# Install or uninstall macOS LaunchAgents for the HoopsLab BET-tier Alert Agent.
# Usage:
#   ./scripts/install_bet_alert_agent.sh install
#   ./scripts/install_bet_alert_agent.sh uninstall
#   ./scripts/install_bet_alert_agent.sh status

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
AGENT_SCRIPT="${REPO_DIR}/pipelines/bet_alert_agent.py"
SYNC_SCRIPT="${REPO_DIR}/scripts/run_hoopslab_exact_sync.sh"
ENV_DIR="${HOME}/.config/hoopslab"
ENV_FILE="${ENV_DIR}/alerts.env"
LAUNCH_DIR="${HOME}/Library/LaunchAgents"
LOG_DIR="${HOME}/Library/Logs/hoopslab"
MORNING_LABEL="com.taajcheema.hoopslab-alerts-morning"
PRETIP_LABEL="com.taajcheema.hoopslab-alerts-pretip"
LIVE_LABEL="com.taajcheema.hoopslab-alerts-live"
MORNING_PLIST="${LAUNCH_DIR}/${MORNING_LABEL}.plist"
PRETIP_PLIST="${LAUNCH_DIR}/${PRETIP_LABEL}.plist"
LIVE_PLIST="${LAUNCH_DIR}/${LIVE_LABEL}.plist"

ACTION="${1:-status}"

ensure_env_file() {
  mkdir -p "${ENV_DIR}" "${LOG_DIR}" "${LAUNCH_DIR}"
  if [ ! -f "${ENV_FILE}" ]; then
    cat > "${ENV_FILE}" <<'EOF'
# HoopsLab Alert Agent local config (chmod 600 — never committed to git)
# Fill in your iMessage Apple ID / phone number and/or private ntfy.sh topic:
HOOPSLAB_IMESSAGE_TO=""
HOOPSLAB_NTFY_TOPIC=""
HOOPSLAB_DISCORD_WEBHOOK=""
HOOPSLAB_API_URL="https://hoopslab-api.onrender.com"
HOOPSLAB_BANKROLL="1000"
HOOPSLAB_KELLY="0.25"
EOF
    chmod 600 "${ENV_FILE}"
    echo "Created ${ENV_FILE} (chmod 600). Edit it to set HOOPSLAB_IMESSAGE_TO / HOOPSLAB_NTFY_TOPIC."
  fi
}

install_agents() {
  ensure_env_file
  chmod +x "${SYNC_SCRIPT}"

  cat > "${MORNING_PLIST}" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>${MORNING_LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>${SYNC_SCRIPT}</string>
    <string>morning</string>
  </array>
  <key>WorkingDirectory</key><string>${REPO_DIR}</string>
  <key>StartCalendarInterval</key>
  <array>
    <dict><key>Hour</key><integer>6</integer><key>Minute</key><integer>32</integer></dict>
  </array>
  <key>StandardOutPath</key><string>${LOG_DIR}/morning.out.log</string>
  <key>StandardErrorPath</key><string>${LOG_DIR}/morning.err.log</string>
</dict>
</plist>
EOF

  cat > "${PRETIP_PLIST}" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>${PRETIP_LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>${SYNC_SCRIPT}</string>
    <string>pretip</string>
  </array>
  <key>WorkingDirectory</key><string>${REPO_DIR}</string>
  <key>StartCalendarInterval</key>
  <array>
    <dict><key>Hour</key><integer>14</integer><key>Minute</key><integer>17</integer></dict>
    <dict><key>Hour</key><integer>15</integer><key>Minute</key><integer>47</integer></dict>
    <dict><key>Hour</key><integer>16</integer><key>Minute</key><integer>47</integer></dict>
    <dict><key>Hour</key><integer>18</integer><key>Minute</key><integer>47</integer></dict>
  </array>
  <key>StandardOutPath</key><string>${LOG_DIR}/pretip.out.log</string>
  <key>StandardErrorPath</key><string>${LOG_DIR}/pretip.err.log</string>
</dict>
</plist>
EOF

  cat > "${LIVE_PLIST}" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>${LIVE_LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>${PYTHON_BIN}</string>
    <string>${AGENT_SCRIPT}</string>
    <string>--mode</string>
    <string>live-once</string>
  </array>
  <key>WorkingDirectory</key><string>${REPO_DIR}</string>
  <key>StartInterval</key><integer>180</integer>
  <key>StandardOutPath</key><string>${LOG_DIR}/live.out.log</string>
  <key>StandardErrorPath</key><string>${LOG_DIR}/live.err.log</string>
</dict>
</plist>
EOF

  launchctl unload "${MORNING_PLIST}" 2>/dev/null || true
  launchctl unload "${PRETIP_PLIST}" 2>/dev/null || true
  launchctl unload "${LIVE_PLIST}" 2>/dev/null || true
  launchctl load -w "${MORNING_PLIST}"
  launchctl load -w "${PRETIP_PLIST}"
  launchctl load -w "${LIVE_PLIST}"
  echo "Installed and loaded HoopsLab Exact-Time LaunchAgents:"
  echo "  - ${MORNING_LABEL} (6:32 AM PT: SDV refresh + Open O/U freeze + CLV grade + Auto-Paper + push)"
  echo "  - ${PRETIP_LABEL} (2:17, 3:47, 4:47, 6:47 PM PT: T-15m freeze + Kalshi book + Auto-Paper + push)"
  echo "  - ${LIVE_LABEL} (live Q1-Q3 REGRESSION_BUY & Halftime 2H poll every 3m)"
  echo "  - Config: ${ENV_FILE}"
}

uninstall_agents() {
  launchctl unload "${MORNING_PLIST}" 2>/dev/null || true
  launchctl unload "${PRETIP_PLIST}" 2>/dev/null || true
  launchctl unload "${LIVE_PLIST}" 2>/dev/null || true
  rm -f "${MORNING_PLIST}" "${PRETIP_PLIST}" "${LIVE_PLIST}"
  echo "Uninstalled HoopsLab LaunchAgents (preserved ${ENV_FILE})."
}

show_status() {
  echo "Env file: ${ENV_FILE} ($( [ -f "${ENV_FILE}" ] && echo 'present' || echo 'missing' ))"
  launchctl list | grep -E "hoopslab-alerts" || echo "No hoopslab-alerts LaunchAgents currently loaded."
}

case "${ACTION}" in
  install) install_agents ;;
  uninstall) uninstall_agents ;;
  status) show_status ;;
  *) echo "Usage: $0 {install|uninstall|status}" >&2; exit 2 ;;
esac
