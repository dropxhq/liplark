#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec .venv/bin/python lipread.py --camera 0 --type
