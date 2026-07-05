#!/usr/bin/env bash
# 跑测试并生成覆盖率报告。
set -euo pipefail
pytest --cov=sonolingua --cov-report=term-missing "$@"
