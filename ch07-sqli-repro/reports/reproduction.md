# Phase 1: 書籍第7章の再現結果

## 前提

- **比較対象の「掲載値」**: 書籍の紙面は手元で参照していない。そのため公式リポジトリ `ml-security-jp`
  (commit `565def08`) の `ch07/Chapter7.ipynb` と `ch07/Chapter7_Practice.ipynb` に保存された実行出力を使った
  (2021-10-02/03, Google Colab, Python 3.7, optuna 2.9.1)。書籍の図表はこのノートブックの出力から作られたと
  考えられるが、紙面の数値と一致するかは未確認である。輪講前に紙面と照合したい。
- **環境**: MacBook Air M2 / CPU, Python 3.12.14, scikit-learn 1.7.2, LightGBM 4.7.0, XGBoost 3.4.1, Optuna 4.9.0。
  API 非互換を最小限修正した点は `README.md` に記載した。
- **データ**: `HttpParamsDataset` (commit `926670a7`)。公式コードと同じく、`payload_train.csv` と `payload_test.csv`
  から norm と sqli のみを取り出して縦に結合し (30,156 行)、`train_test_split(test_size=0.2, random_state=101)`
  で再分割した。
- 実行コマンド: `./run_all.sh` (個別には `./run.sh python -u src/r1_eda.py` など)。ログは `results/logs/`。

## 再現結果の一覧

自動集計 `results/summary_reproduction.csv` から作成した。

| # | 項目 | 掲載値 (公式ノートブック出力) | 実測 | 一致 |
|---|---|---|---|---|
| 2 | 正常の平均エントロピー (payload_train) | 2.765808 | 2.765808 | ✔ |
| 2 | SQLi の平均エントロピー (payload_train) | 4.289380 | 4.289380 | ✔ |
| 3 | SQLi のうち `)` を含む割合 | 90.91% | 90.91% (6,577/7,235) | ✔ |
| 3 | 正常のうち `)` を含む割合 | 0.01% | 0.01% (1/12,870) | ✔ |
| 4 | 決定木 best_params (Chapter7) | entropy, max_depth=1 | entropy, max_depth=1 | ✔ |
| 4 | 決定木 正解率 / 混同行列 | 96.71751% / [[3847,0],[198,1987]] | 96.71751% / [[3847,0],[198,1987]] | ✔ |
| 4' | 決定木 (練習問題版) best_params | entropy, max_depth=39 | entropy, max_depth=39 | ✔ |
| 4' | 決定木 (練習問題版) 正解率 / 混同行列 | 98.29244% / [[3813,34],[69,2116]] | 98.30902% / [[3813,34],[68,2117]] | 1件差 (後述) |
| 5 | TF-IDF の特徴数 (文字) | 43 | 43 (同じ文字集合) | ✔ |
| 5 | LightGBMTunerCV の "Best score" (=1−logloss) | 0.9990562 | 0.9989383 | 近い (後述) |
| 5 | LightGBM best_params | num_leaves=112, feature_fraction=0.452, ... | num_leaves=177, feature_fraction=0.5, ... | 不一致 (後述) |
| 5 | LightGBM 正解率 / 混同行列 | 99.96684% / [[3847,0],[2,2183]] | 99.96684% / [[3847,0],[2,2183]] | ✔ |
| 6 | 練習 LightGBM 正解率 / 混同行列 | 99.96684% / [[3847,0],[2,2183]] | 99.96684% / [[3847,0],[2,2183]] | ✔ |
| 6 | 練習 XGBoost の目的関数値 (30試行) | 全試行 0.000331565 (1種類) | 全試行 0.000331565 (1種類) | ✔ |
| 6 | 練習 XGBoost 正解率 (コード上の表示) | 99.96684% | 99.96684% | ✔ (※実体は LightGBM) |
| 6 | 練習 アンサンブル 正解率 / 混同行列 | 99.96684% / [[3847,0],[2,2183]] | 99.96684% / [[3847,0],[2,2183]] | ✔ |

**結論**: 公式コードの条件を保ったまま、全項目をほぼ再現できた。最終的な正解率と混同行列は、練習問題版の
決定木で1件ずれた以外はすべて一致した。ただし項目 4 と 6 の「一致」は、後述するとおり**バグを含むコードの
出力が再現された**ことを意味しており、書籍の主張 (モデルの性能比較) を裏付けるものではない。

---

## (1) データセットの調査

**目的**: 件数・ラベル分布・欠損・文字列長・攻撃種別を確かめ、README の記載と照合する。

**結果** (`results/r1_eda.json`, `results/r1_length_stats.csv`):

| ファイル | 行数 | norm | sqli | xss | path-traversal | cmdi | 欠損 | 重複payload |
|---|---|---|---|---|---|---|---|---|
| payload_full.csv | 31,067 | 19,304 | 10,852 | 532 | 290 | 89 | 0 | 0 |
| payload_train.csv | 20,712 | 12,870 | 7,235 | 355 | 193 | 59 | 0 | 0 |
| payload_test.csv | 10,355 | 6,434 | 3,617 | 177 | 97 | 30 | 0 | 0 |
| payload_test_lexical.csv | 1,106 | 1,000 | – (sql-syntax 87) | – (js-syntax 19) | – | – | 0 | 0 |

- 件数は README の記載 (norm 19,304 / anom 11,763 / sqli 10,852 ほか) と一致した。README 冒頭の
  "over 3100 values" は 31,067 の誤記と考えられる。
- `payload_full` は `payload_train` と `payload_test` を合わせたものと完全に一致する (多重集合として同一)。
- `length` 列が `len(payload)` と一致しない行が 15 行ある。すべて xss で、エスケープ文字 `\\` の数え方の
  違いと考えられる。norm と sqli には不一致がないので、書籍の実験には影響しない。
- 文字列長の中央値は norm が 9 文字、sqli が 75 文字である。分布の重なりは小さい (`figures/r1_length_entropy.png`)。
- `payload_test_lexical.csv` は README に説明がない。中身は、英語の自然文コメント (norm 1,000件)、
  完全な SQL 文 (sql-syntax 87件)、JavaScript (19件) である。書籍では使われていない。E5 で分布外データとして使った。

## (2) エントロピー

**条件**: 公式と同じく `payload_train.csv` のみを使い、同じ `H_entropy` 関数で計算した。

**結果**: 正常 2.7658 (SD 0.677, 中央値 2.75)、SQLi 4.2894 (SD 0.417, 中央値 4.40)。掲載値と小数第6位まで一致した。
ヒストグラム: `figures/r1_entropy_hist.png` (公式と同じ bins=30, range=(0,6))、`figures/r1_entropy_overlay.png`。

**補足**: エントロピーは文字列長と強く相関する (log 長との相関 r = 0.93; `figures/r1_length_entropy.png`)。
長い文字列ほど使われる文字の種類が増えるため、エントロピーの差の大部分は長さの差で説明できる。
書籍のように、エントロピーが「SQL らしさ」を独立に捉える特徴量だと解釈するのは慎重にすべきである。

## (3) 閉じ括弧の出現割合

**結果**: SQLi 90.91% (6,577/7,235)、正常 0.01% (1/12,870)。掲載値と一致した。正常で `)` を含む唯一の行は
`baleares (illes)` (スペインの地名) である。train+test 全体でもこの1行だけだった。
攻撃種別ごとの割合: xss 56.8%、cmdi 14.6%、path-traversal 0% (`figures/r1_close_paren_rate.png`)。

## (4) 手動特徴量 + 決定木

**条件**: 特徴量は (CSV の `length`, エントロピー, 閉じ括弧の有無)。`cross_validate` の既定 5-fold の正解率を
目的関数とし、`optuna.create_study()` (**既定の minimize**) で `timeout=60` 秒探索した。
追加したのは `TPESampler(seed=0)` と `random_state=0` だけである。

**結果** (`results/r2_dt.json`, `figures/r2_dt_confusion.png`):
- Chapter7 版: best_params = {entropy, max_depth=1}。テスト正解率 96.71751%、混同行列は掲載値と完全に一致した。
  60秒で約2,000試行が実行された (Colab では 538 試行)。
- 練習問題版 (`neg_log_loss`, `StratifiedKFold(shuffle, rs=42)`, minimize): best_params = {entropy, 39} で一致した。
  テスト正解率は 98.30902% で、掲載値 98.29244% と FN が1件異なった。

**差異の調査 (練習問題版の1件差)**: 公式コードは `DecisionTreeClassifier` に `random_state` を与えていない。
depth=39 の深い木では、同じ不純度の分割候補が複数あるとき、どれを選ぶかが乱数に依存する。
`random_state` を 0〜49 に変えて同じパラメータで学習すると、テスト正解率は 98.226%〜98.326% の幅で変わった。
そのうち random_state = 28, 44 で、掲載値の混同行列 [[3813,34],[69,2116]] が**そのまま再現された**
(`results/r2_R4b_random_state_sweep.csv`)。したがってこの差は、乱数 seed が指定されていないことによる
ばらつきで説明できる。掲載値に合わせるための seed の選び直しはしていない (報告値は random_state=0 の結果)。

**注意 (E1・E3 で詳述)**: max_depth=1 の決定木は、正解率を**最小化**した結果として選ばれた
「探索空間で最も悪い設定」である。その予測は「`)` を含めば SQLi」というルールと 30,156 行すべてで一致した。

## (5) 文字 Unigram TF-IDF + LightGBM

**条件**: `TfidfVectorizer(analyzer='char', ngram_range=(1,1), min_df=0.1)` を**分割前の全データで fit** した。
`LightGBMTunerCV` は既定設定 (5-fold 層化, 1000 rounds, 早期終了なし, 68 試行の段階的探索) で、
最終モデルは `lgb.train(num_boost_round=100)` とした。いずれも公式どおりである。

**結果** (`results/r3_lgbm.json`, `figures/r3_lgbm_confusion.png`):
- 特徴は 43 文字で、掲載値と同じ文字集合だった。
- テスト正解率 99.96684%、混同行列 [[3847,0],[2,2183]] で、掲載値と完全に一致した。
- 探索時間は M2 単独実行で約12分 (712秒)。Colab では約24分だった。
- 誤分類された2件はどちらも SQLi ラベルで、payload は `-3752` と `1wwis` だった。SQL の記号を一切含まない
  英数字だけの文字列である。データ全体でこの種の SQLi 行はこの2件しかなく、2件とも公式分割のテスト側に入っていた
  (`results/e3_rule_baseline.json` の `sqli_alnum_only`)。文字列だけでは正常値と区別できないので、
  **このテスト分割で到達しうる最良値は事実上 99.96684% (誤り2件)** である。

**差異の調査 (best_params / Best score の不一致)**: `LightGBMTunerCV` の段階的探索は、Optuna の
サンプラー (旧版は seed 未指定) と `lgb.cv` の bagging などの乱数に依存する。ライブラリの版も異なる
(LightGBM 2.x→4.7, Optuna 2.9→4.9)。このため選ばれるパラメータは一致しない。それでも探索中の CV logloss は
同程度 (0.00094 vs 0.00106) で、最終的なテスト予測は同じになった。この程度のパラメータの違いは、
このデータでは結果を左右しない (E4 でも、別の探索空間で同じ2件の誤りになった)。
なお書籍の "Best score: 0.99906" は `1 − binary_logloss` であり、**正解率ではない**。
"score" という表示は正解率と誤読されやすいので、輪講では注意して説明したい。

## (6) 練習問題: LightGBM + XGBoost のアンサンブル

**条件**: 公式コードをバグも含めてそのまま実行した。LightGBMTunerCV は早期終了 100 rounds、
`StratifiedKFold(5)` を使う。XGBoost は `XGBRegressor` を Optuna で 30 試行探索し、
最終予測を `preds_ans = 0.5 × LightGBM ラベル + 0.5 × XGBoost 出力` → `np.rint` で作る。

**結果** (`results/r4_ensemble.json`, `figures/r4_ensemble_confusion.png`): LightGBM、XGBoost (表示値)、
アンサンブルの3つとも 99.96684% / [[3847,0],[2,2183]] になり、掲載値と一致した。
XGBoost の目的関数値は、掲載値と同じく 30 試行すべてで 0.000331565 の1種類だった。

**差異ではなく「バグの再現」であることの確認** (公式コードを読んで特定し、実測で裏付けた):

1. **変数の取り違え**: XGBoost の目的関数は `pred = regr.predict(X_test)` を計算している。しかし続く行の
   `pred_labels = np.rint(preds)` は、直前のセルで作った **LightGBM の予測 `preds`** を参照している。
   そのため目的関数値はハイパーパラメータに依存しない定数 (1 − LightGBM の正解率) になる。
   30 試行がすべて同点なので、探索は機能せず、試行 0 の乱数パラメータが best になる。
2. **最終評価も LightGBM**: `pred_labels_xgb_round = np.rint(preds)` も LightGBM の予測なので、
   「XGBoost 99.96684%」は LightGBM の結果そのものである。
3. **テストデータでのチューニング**: 目的関数は X_test の正解率を使っている (変数の取り違えがなければ、
   テストデータへの過適合になる設計)。
4. **XGBoost 自身の予測** (診断): 本環境で選ばれたパラメータ (eta=2.5e-4, reg_alpha=892 など) では、
   予測が全行で定数 0.3593 (≈ SQLi の事前確率) になり、全件を正常と判定した。正解率は 63.78% だった。
   30 試行すべてで同じく定数予測 (63.78%) だった。強い L1 正則化 (reg_alpha 0〜1000 の一様分布) により、
   木が分割されないためである。公式ノートブックの出力に残る book の best_params (試行0) で XGBoost を
   学習すると、XGBoost 単体の正解率は 96.7175% (FP0, FN198) になり、閉じ括弧ルールと同じ混同行列だった
   (`results/r4b_xgb_book_params.json`。ライブラリの版が異なるため推定値)。
5. **アンサンブルの構造**: LightGBM 側は 0/1 のラベル、XGBoost 側は 0〜1 の連続値で、それを 0.5 ずつ足して
   `np.rint` で丸めている。XGBoost の出力 x が 0<x<1 であれば、LightGBM が 1 なら 0.5+0.5x > 0.5 → 1、
   LightGBM が 0 なら 0.5x < 0.5 → 0 となる。つまり**常に LightGBM のラベルと一致する**。
   本環境の実測でも、LightGBM 単体と判定が変わった行は 0 件だった。
   この設計では、XGBoost が何を出力してもアンサンブルの結果に影響しない。

**結論**: 練習問題の「XGBoost もアンサンブルも 99.96684%」は、LightGBM 単体の結果を3回表示したものである。
アンサンブル学習の効果は、この実験からは何も言えない。

## 再現実験の限界

- 掲載値として紙面ではなく公式ノートブックの出力を用いた。
- ライブラリの版を当時に揃えていない (macOS arm64 で LightGBM 2.x / Optuna 2.9 の組み合わせを
  ビルドする負担が大きいため)。LightGBMTunerCV の best_params が一致しないのはこのためでもある。
  ただし最終的な指標はすべて一致または説明可能な差だった。
- `timeout=60` による探索は計算機の速度に依存する (Colab 538 試行 vs M2 約2,000試行)。
  今回はどちらの環境でも試行数が十分多く、大域的最小の depth=1 に到達したので、結果は変わらなかった。
  試行数が少ないと、minimize でも depth=1 に届かず深い木が選ばれることがある (E1 の 50 試行では 5 seed 中 2 回だけ depth=1)。
  この点でも、書籍の結果は探索予算に依存している。
