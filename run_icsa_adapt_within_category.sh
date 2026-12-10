#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
suite="${1:-FR}"
if (( $# )); then shift; fi
exec "${PYTHON:-python}" -m adapt.launch --config "${CONFIG:-configs/within_category_xception.yaml}" --suite "$suite" "$@"
