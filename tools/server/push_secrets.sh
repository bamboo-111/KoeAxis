#!/usr/bin/env bash
# Push KoeAxis API settings from the operator's local environment to the server.
# Run this yourself in your own terminal. Values are read from environment
# variables, sent over ssh stdin and written to /etc/koeaxis/server.env
# (root, mode 600). Only variable names are printed: no values, lengths or hashes.
# Usage: tools/server/push_secrets.sh root@HOST
set -euo pipefail
set +x

TARGET="${1:-}"
[ -n "$TARGET" ] || { echo "usage: $0 user@host" >&2; exit 2; }

REQUIRED=(GEMINI_API_KEY QIANWEN_API_KEY GEMINI_BASE_URL)
FIXED=("REAL_LLM_STAGES_ONLINE=1" "KOEAXIS_AUDIO_TTL_HOURS=24")
REMOTE_PATH="${KOEAXIS_REMOTE_ENV:-/etc/koeaxis/server.env}"
TRANSPORT="${KOEAXIS_PUSH_TRANSPORT:-ssh}" # tests replace this with a fake

payload=""
missing=()
for name in "${REQUIRED[@]}"; do
  value="${!name-}"
  if [ -z "$value" ]; then missing+=("$name"); continue; fi
  case "$value" in *$'\n'*|*$'\r'*) echo "variable $name contains a line break; refusing" >&2; exit 3;; esac
  payload+="${name}=${value}"$'\n'
done
if [ "${#missing[@]}" -gt 0 ]; then
  echo "missing local variables: ${missing[*]}" >&2
  exit 4
fi
for line in "${FIXED[@]}"; do payload+="${line}"$'\n'; done

remote_cmd="umask 077 && mkdir -p \"\$(dirname '$REMOTE_PATH')\" && tmp=\$(mktemp '$REMOTE_PATH.XXXXXX') && cat > \"\$tmp\" && chown root:root \"\$tmp\" && chmod 600 \"\$tmp\" && mv -f \"\$tmp\" '$REMOTE_PATH'"

printf '%s' "$payload" | $TRANSPORT "$TARGET" "$remote_cmd"

echo "written to $TARGET:$REMOTE_PATH (mode 600). variables:"
for name in "${REQUIRED[@]}"; do echo "  $name"; done
for line in "${FIXED[@]}"; do echo "  ${line%%=*}"; done
