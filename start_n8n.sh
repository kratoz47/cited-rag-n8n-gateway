#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export N8N_USER_FOLDER="$PROJECT_DIR/.n8n"
export N8N_HOST="127.0.0.1"
export N8N_PORT="5678"
export N8N_PROTOCOL="http"
export WEBHOOK_URL="http://127.0.0.1:5678/"
export N8N_DIAGNOSTICS_ENABLED="false"
export N8N_PERSONALIZATION_ENABLED="false"
export N8N_ENFORCE_SETTINGS_FILE_PERMISSIONS="true"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

mkdir -p "$N8N_USER_FOLDER"

if command -v n8n >/dev/null 2>&1; then
  exec n8n start
elif [ -x "$PROJECT_DIR/node_modules/.bin/n8n" ]; then
  exec "$PROJECT_DIR/node_modules/.bin/n8n" start
else
  exec npx --yes n8n start
fi
