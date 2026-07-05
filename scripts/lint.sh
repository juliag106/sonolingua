#!/usr/bin/env bash
# 跑 lint + 格式检查 + 类型检查。
set -euo pipefail
ruff check .
ruff format --check .
mypy sonolingua
