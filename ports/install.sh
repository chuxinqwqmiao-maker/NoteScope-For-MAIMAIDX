#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
set -eu
# Finder may start a shell without the package manager's path.
PATH="${PATH:-/usr/bin:/bin}:/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin"
export PATH PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
base=$(CDPATH='' cd -P "$(dirname "$0")" && pwd)
if [ -f "$base/ports/install.py" ]; then
    base="$base/ports"
fi
if [ -n "${NOTESCOPE_PYTHON:-}" ]; then
    py=$NOTESCOPE_PYTHON
else
    py=''
    for name in python3.12 python3.11 python3.13 python3; do
        if command -v "$name" >/dev/null 2>&1 && "$name" -I -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
            py=$name
            break
        fi
    done
fi
if [ -z "$py" ]; then
    printf '%s\n' '需要 64 位 Python 3.10 以上版本，建议安装 Python 3.12 并提供 venv。' >&2
    exit 1
fi
exec "$py" -I -B -X utf8 "$base/install.py" "$@"
