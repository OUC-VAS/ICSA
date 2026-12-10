#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
for suite in FS FR EFS; do
    bash run_icsa_adapt_within_category.sh "$suite" "$@"
done
