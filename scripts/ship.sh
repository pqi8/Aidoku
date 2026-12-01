#!/usr/bin/env bash
# Ship the committed app-library branch from any Mac: publish to https://apps.local.pqi8.com now.
# See ~/repos/app-library/scripts/ship.
set -euo pipefail
cd "$(dirname "$0")/.."
exec "$HOME/repos/app-library/scripts/ship" aidoku "$@"
