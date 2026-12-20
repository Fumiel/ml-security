"""Phase 1 (5): 文字単位 Unigram TF-IDF + LightGBM の再現 (Chapter7.ipynb セル21-28)。

公式条件 (維持):
  - TfidfVectorizer(ngram_range=(1,1), analyzer='char', min_df=0.1) を **分割前の全30,156行** に fit_transform
  - train_test_split(test_size=0.2, shuffle=True, random_state=101)
  - optuna.integration.lightgbm.LightGBMTunerCV(params, train)  (既定: 5-fold stratified, num_boost_round=1000, 早期終了なし)
  - 最終モデルは lgb.train(..., num_boost_round=100)、np.rint(予測確率) でラベル化
  - 表示上の "Best score" = 1 - tuner.best_score (binary_logloss)

API 非互換による最小限の修正:
  - v.get_feature_names() -> v.get_feature_names_out()   (scikit-learn 1.2 で削除)
  - lgb.train(..., verbose_eval=0) の引数削除             (LightGBM 4.0 で削除; params の verbosity=-1 で無出力)
  - LightGBMTunerCV(..., optuna_seed=0, show_progress_bar=False) を追加 (再現性の記録のため)
"""
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import optuna.integration.lightgbm as olgb
from sklearn.feature_extraction.text import TfidfVectorizer

from common import (RESULTS, SEED, env_info, load_official_concat, metrics, official_split, plot_confusion, save_json,
                    savefig, setup_mpl)

optuna.logging.set_verbosity(optuna.logging.WARNING)
(RESULTS / "models").mkdir(exist_ok=True)

df = load_official_concat()
y = df["label"].values
vec_opts = {"ngram_range": (1, 1), "analyzer": "char", "min_df": 0.1}
v = TfidfVectorizer(**vec_opts)
X = v.fit_transform(df["payload"])  # 公式どおり分割前に全データで fit (E2 で検証するデータリーク)
features = v.get_feature_names_out()
tr, te = official_split(len(df))
X_train, X_test, y_train, y_test = X[tr], X[te], y[tr], y[te]

params = {"objective": "binary", "metric": "binary_logloss", "verbosity": -1, "boosting_type": "gbdt"}
train = olgb.Dataset(X_train, y_train)
t0 = time.time()
tuner = olgb.LightGBMTunerCV(params, train, optuna_seed=SEED, show_progress_bar=False)
tuner.run()
tune_sec = time.time() - t0
best_params = tuner.best_params
print("Best score (1 - logloss, 公式の表示):", 1 - tuner.best_score, "elapsed", tune_sec)
print("Best params:", best_params)

final_params = {k: best_params[k] for k in ["objective", "metric", "verbosity", "boosting_type", "lambda_l1", "lambda_l2",
                                            "num_leaves", "feature_fraction", "bagging_fraction", "bagging_freq",
                                            "min_child_samples"]}
gbm = lgb.train(final_params, lgb.Dataset(X_train, label=y_train), num_boost_round=100)
gbm.save_model(str(RESULTS / "models" / "r3_lgbm_book.txt"))
preds = gbm.predict(X_test)
pred_labels = np.rint(preds)
m = metrics(y_test, pred_labels)
print(f"Accuracy: {100 * m['accuracy']:.5f} %", [[m['tn'], m['fp']], [m['fn'], m['tp']]])

trials = tuner.study.trials_dataframe()
trials.to_csv(RESULTS / "r3_tuner_trials.csv", index=False)
mis = df.iloc[te][pred_labels != y_test][["payload", "attack_type", "label"]].assign(pred_proba=preds[pred_labels != y_test])
mis.to_csv(RESULTS / "r3_misclassified.csv", index=False)
out = {
    "env": env_info(), "vectorizer": vec_opts, "n_features": len(features), "features": features.tolist(),
    "split": {"seed": 101, "test_size": 0.2, "n_train": len(tr), "n_test": len(te)},
    "tuner": {"n_trials": len(tuner.study.trials), "elapsed_sec": tune_sec, "best_logloss": tuner.best_score,
              "book_style_best_score_1_minus_logloss": 1 - tuner.best_score, "best_params": best_params,
              "num_boost_round_tuning": 1000, "num_boost_round_final": 100, "optuna_seed": SEED, "lgb_cv_seed": 0},
    "test": m,
    "misclassified": mis.to_dict(orient="records"),
    "book_notebook": {"n_features": 43, "best_score_display": 0.9990561759048138,
                      "best_params": {"lambda_l1": 1.0716032649181985e-05, "lambda_l2": 0.013416023863658654, "num_leaves": 112,
                                      "feature_fraction": 0.452, "bagging_fraction": 0.5210826190660858, "bagging_freq": 3,
                                      "min_child_samples": 100},
                      "accuracy": 0.9996684, "cm": [[3847, 0], [2, 2183]]},
}
plt = setup_mpl()
fig, ax = plt.subplots(figsize=(3.6, 3.2))
plot_confusion(ax, [[m["tn"], m["fp"]], [m["fn"], m["tp"]]], f"R5: TF-IDF + LightGBM (book cond.)\nacc={m['accuracy']:.5%}")
fig.tight_layout()
savefig(fig, "r3_lgbm_confusion")
save_json(out, "r3_lgbm.json")
