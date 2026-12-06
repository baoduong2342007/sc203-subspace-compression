#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
python -m ruff check .
python -m unittest discover -s tests -v
python -m build
