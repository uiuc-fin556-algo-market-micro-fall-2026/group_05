#!/bin/sh
set -eu
# Read-only machine checks, no dataset discovery or credential output.
cd "$(dirname "$0")/.."
uname -sm
python3 --version
command -v git || true
df -h .
python3 -m marketmaker.cli --config configs/default.toml doctor
