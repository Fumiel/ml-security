# 『セキュリティエンジニアのための機械学習』第7章 SQLインジェクション検出: 再現実験と追加検証

櫻井研究室 輪講用。書籍第7章 (および練習問題) の実験を、公式コードと同じ条件で再現した。
加えて、実験設計上の問題点 (E1〜E6) を1つずつ切り分けて検証した。
目的は検出器の開発ではなく、**書籍の実験結果の妥当性を検証すること**である。

- 再現結果: [`reports/reproduction.md`](reports/reproduction.md)
- 問題点と追加実験の結果・考察: [`reports/analysis.md`](reports/analysis.md)
- 輪講で説明・議論するポイント: [`reports/seminar-notes.md`](reports/seminar-notes.md)
- 結果を一覧するノートブック (実行済み): [`notebooks/ch07_results.ipynb`](notebooks/ch07_results.ipynb)
- 自動集計表: [`results/summary.md`](results/summary.md)

## 参照したもの (いずれも変更していない)

| 対象 | パス | コミット SHA |
|---|---|---|
| 書籍公式リポジトリ oreilly-japan/ml-security-jp | `../ml-security-jp` (`ch07/Chapter7.ipynb`, `ch07/Chapter7_Practice.ipynb`) | `565def0834d063281ff0776918ad829020919752` (2022-11-23, upstream HEAD と一致) |
| データセット Morzeux/HttpParamsDataset | `../HttpParamsDataset` | `926670a710283f87c05b554680facf3f9530548c` (2020-09-04, upstream HEAD と一致) |

- 正誤表は公式 README を確認した。第7章の記載は P.170 の本文修正だけで、コードの修正はない。サンプルコード全体については `optuna==2.9.0` の指定がある。
- 公式リポジトリの Issue #1 (2022-12) では、第7章 pp.179-180 の Optuna 最適化方向の誤りが指摘されている (正誤表には未反映)。これを E1 で検証した。
- 書籍の紙面は手元で参照していない。そのため「掲載値」には、**公式ノートブックに保存された実行出力** (2021-10, Google Colab, Python 3.7, optuna 2.9.1) を用いた。紙面の数値と照合する場合は `reports/reproduction.md` の表に追記すること。

## ディレクトリ構成

```
ch07-sqli-repro/
├── README.md            このファイル
├── pyproject.toml, uv.lock   依存関係 (uv)
├── run.sh               1スクリプトを実行するラッパー (libomp の参照先を設定)
├── run_all.sh           全実験を順に実行
├── src/
│   ├── common.py        データ読込 (公式 func_preprocessing と同一)・評価指標・図の共通設定
│   ├── models.py        E2/E4-E6 共通のパイプライン・探索空間・Optuna 探索
│   ├── r1_eda.py        Phase1 (1)-(3) データ調査・エントロピー・閉じ括弧
│   ├── r2_dt.py         Phase1 (4) 手動特徴量+決定木 (Chapter7 版 / 練習問題版)
│   ├── r3_lgbm.py       Phase1 (5) TF-IDF + LightGBMTunerCV
│   ├── r4_ensemble.py   Phase1 (6) 練習問題 LightGBM + XGBoost アンサンブル
│   ├── e1_optuna_direction.py ... e6_importance.py   Phase2 追加実験
│   ├── summarize.py     結果の集約 (results/summary*.csv, summary.md)
│   └── make_notebook.py 結果確認用ノートブックの生成
├── notebooks/ch07_results.ipynb   results/ と figures/ を読み込んで表示 (実行済み)
├── results/             JSON / CSV / ログ / 学習済み LightGBM (models/)
├── figures/             PNG (200 dpi) と SVG
└── reports/             reproduction.md, analysis.md, seminar-notes.md
```

## 環境構築

検証環境: MacBook Air (Apple M2, 16 GB), macOS (darwin 27), CPU のみ。

```bash
cd ch07-sqli-repro
uv sync            # .venv に Python 3.12 と依存ライブラリを導入 (グローバル環境は変更しない)
```

主要ライブラリのバージョン (`uv.lock` で固定。詳細は `results/requirements-freeze.txt` / `results/environment.json`):

| ライブラリ | 本実験 | 公式ノートブック実行時 (Colab, 2021-10) |
|---|---|---|
| Python | 3.12.14 | 3.7 |
| numpy | 2.5.5 | 1.19.5 |
| pandas | 2.3.3 | (Colab 既定) |
| scikit-learn | 1.7.2 | (Colab 既定, 0.22-1.0 系) |
| lightgbm | 4.7.0 | (Colab 既定, 2.x 系) |
| xgboost | 3.4.1 | (Colab 既定, 0.90 系: `reg:linear` 警告より) |
| optuna | 4.9.0 (+ optuna-integration 4.9.0) | 2.9.1 |

**libomp について**: LightGBM と XGBoost の macOS arm64 wheel は `libomp.dylib` を必要とする。
Homebrew で `libomp` を入れるとグローバル環境が変わるため、使わなかった。代わりに `run.sh` で
`DYLD_FALLBACK_LIBRARY_PATH` を scikit-learn wheel 同梱の `.venv/.../sklearn/.dylibs` に向けている。
3つのライブラリが同じ libomp を共有する。

## 実行方法

```bash
./run_all.sh                       # 全実験 (M2 で約40〜60分。大半は r3 の LightGBMTunerCV)
./run.sh python -u src/e4_controlled.py   # 個別に実行する場合
```

依存関係: `e5`・`e6` は `e4` が出力する `results/e4_best_params.json` を使う。`e6` は `r3` が保存した
`results/models/r3_lgbm_book.txt` も読む。

## 公式コードからの変更点 (API 非互換への最小限の修正)

| 箇所 | 公式コード | 本実験 | 理由 |
|---|---|---|---|
| TF-IDF 特徴名 | `v.get_feature_names()` | `v.get_feature_names_out()` | scikit-learn 1.2 で削除 |
| `lgb.train` | `verbose_eval=0` | 引数を削除 | LightGBM 4.0 で削除 (`verbosity=-1` で無出力) |
| 練習問題 `LightGBMTunerCV` | `verbose_eval=100, early_stopping_rounds=100` | `callbacks=[lgb.early_stopping(100)]` | optuna-integration 4.x / LightGBM 4.x で引数削除 |
| ラベル変換 | `label.replace({"norm":0,"anom":1})` | `label.map(...)` | pandas 2.2 の暗黙ダウンキャスト非推奨への対応 (結果は同一) |
| `optuna.integration.lightgbm` | そのまま | そのまま (FutureWarning のみ) | Optuna 4.9 でも動作 |
| `suggest_loguniform` 等 | そのまま | そのまま (非推奨警告のみ) | Optuna 4.9 でも動作 |

再現性のために追加したもの (アルゴリズムは変えていない):
- Optuna `TPESampler(seed=0)`、`LightGBMTunerCV(optuna_seed=0)`、`DecisionTreeClassifier(random_state=0)`
- `PYTHONHASHSEED=0`

ライブラリの既定値の違いで結果が変わりうる箇所:
- XGBoost 2.0 以降は `tree_method` の既定が `hist` (旧: `exact`/`approx`)。
- `XGBRegressor` の既定目的関数は名称が `reg:linear` から `reg:squarederror` に変わったが、中身は同じ二乗誤差。

## 乱数 seed とデータ分割

| 用途 | 設定 |
|---|---|
| 書籍再現・E1-E4・E6 のテスト分割 | `train_test_split(test_size=0.2, shuffle=True, random_state=101)` (公式と同一。層化なし。train 24,124 / test 6,032) |
| 交差検証 (E2, E4, 練習問題版 DT) | `StratifiedKFold(5, shuffle=True, random_state=42)` |
| Chapter7 版 DT の交差検証 | `cross_validate` 既定の `cv=5` (シャッフルなし StratifiedKFold) |
| Optuna | `TPESampler(seed=0)` (E1 は seed 0-4) |
| 分割 seed の頑健性 (E4/E5) | 層化 `train_test_split(random_state=0..4)`、`StratifiedGroupKFold(5, shuffle, random_state=0..4)` の fold0 |

テストデータは、ハイパーパラメータ探索にも特徴量選択にも使っていない。例外は、書籍の再現条件として明示した
次の2つだけである:
- r4 で XGBoost の目的関数がテストデータを参照する公式コードを、そのまま再現した部分
- r3/r4 で TF-IDF を全データで fit する公式条件

評価指標は、正例を SQLi (=1) として Accuracy, Precision, Recall, F1, FPR (誤検知率 = FP/(FP+TN)), 混同行列 (TN, FP, FN, TP) を記録した。

## 安全性

既存データセットを使ったオフラインの文字列分類に限っている。payload を実行したり、実環境に送信したりはしていない。
