#!/usr/bin/env bash
# 実験実行ラッパー: uv の仮想環境で実行する。
# LightGBM / XGBoost の macOS arm64 wheel は libomp.dylib を必要とするため、
# グローバル環境 (Homebrew 等) を変更せず、scikit-learn wheel に同梱された libomp を参照させる。
set -euo pipefail
cd "$(dirname "$0")"
uv sync --frozen >/dev/null 2>&1 || uv sync
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/sklearn/.dylibs"
export PYTHONHASHSEED=0
export PYTHONPATH="$PWD/src"
exec uv run --frozen "$@"
