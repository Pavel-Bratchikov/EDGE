#!/bin/sh
set -eu

app_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
chess_python=${FIREFLY_CHESS_PYTHON:-"$HOME/micromamba/envs/lc0-build/bin/python"}

if [ ! -x "$chess_python" ]; then
    printf 'Не найден Python из окружения lc0-build: %s\n' "$chess_python" >&2
    exit 1
fi

FIREFLY_CHESS_PACKAGE=$("$chess_python" -B -c 'import chess; print(chess.__file__)')
export FIREFLY_CHESS_PACKAGE
exec /usr/bin/python3 -B "$app_dir/app.py"
