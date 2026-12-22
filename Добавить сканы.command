#!/bin/zsh
set -e
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:$PATH"
if [[ -x ../.venv/bin/python ]]; then
    ../.venv/bin/python append_scans.py
else
    python3 append_scans.py
fi
