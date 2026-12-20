#!/usr/bin/env bash
# 全実験を順番に実行する (MacBook Air M2 / CPU で合計 約40-60分)。
# 各スクリプトの標準出力は results/logs/ に保存する。
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results/logs
run() { echo "=== $1 ==="; ./run.sh python -u "src/$1.py" 2>&1 | grep -v -E "Warning|warnings.warn|import optuna.integration" | tee "results/logs/$1.log"; }

./run.sh python -c "import common, json; print(json.dumps(common.env_info(), indent=1))" > results/environment.json
uv pip freeze > results/requirements-freeze.txt

run r1_eda              # Phase1 (1)-(3)
run r2_dt               # Phase1 (4)   ※ timeout=60s x2 (公式どおり)
run r3_lgbm             # Phase1 (5)   ※ LightGBMTunerCV 68試行 x 1000 rounds (最も時間がかかる)
run r4_ensemble         # Phase1 (6)
run r4b_xgb_book_params # Phase1 (6) 補足診断
run e1_optuna_direction # E1
run e2_tfidf_leak       # E2
run e3_rule_baseline    # E3
run e4_controlled       # E4 (E5/E6 は E4 の best params を使う)
run e5_dataset_bias     # E5
run e6_importance       # E6 (R3 のモデルも読む)
run summarize
run make_notebook
./run.sh jupyter nbconvert --to notebook --execute --inplace notebooks/ch07_results.ipynb
echo "done"
