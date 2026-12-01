#!/usr/bin/env bash
# Refresh the 100-whānau panel from the published Google Sheet (Panel tab).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
URL="https://docs.google.com/spreadsheets/d/1rpJK4FSR52L4iZvmD__5CICq58qErB5bvwPZzxqrnLQ/export?format=xlsx&gid=1188472479"
curl -sL -o "$ROOT/data/panel_100.xlsx" "$URL"
echo "Wrote $ROOT/data/panel_100.xlsx"