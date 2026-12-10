#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec "${PYTHON:-python}" -m adapt.launch --config "${CONFIG:-configs/cross_category_xception.yaml}" "$@"
