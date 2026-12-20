"""Phase 1 (6): 練習問題 (Chapter7_Practice.ipynb セル25-32) の LightGBM + XGBoost アンサンブルの再現。

公式コードをそのまま再現する部分 (バグも含めて維持):
  - TF-IDF は分割前の全データで fit (Chapter7 と同じ)
  - LightGBMTunerCV(params, train, verbose_eval=100, early_stopping_rounds=100, folds=StratifiedKFold(n_splits=5))
  - XGBoost の目的関数: XGBRegressor を X_train で学習し **X_test で正解率を計算** (テストデータでのチューニング)。
    さらに `pred_labels = np.rint(preds)` が XGBoost の予測 `pred` ではなく、直前セルの LightGBM の予測 `preds`
    を参照している (変数名の取り違え)。そのため目的関数値はハイパーパラメータに依存しない定数になる。
  - 最終評価でも `pred_labels_xgb_round = np.rint(preds)` と LightGBM の予測を評価している。
  - アンサンブル: preds_ans = pred_labels_lgb*0.5 + pred_labels_xgb*0.5 (LGBは0/1ラベル, XGBは回帰の生出力), np.rint

API 非互換による最小限の修正:
  - verbose_eval=100, early_stopping_rounds=100 -> callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)]
    (optuna-integration 4.x / LightGBM 4.x で引数削除)
  - lgb.train(..., verbose_eval=0) の削除
  - suggest_loguniform / suggest_uniform は Optuna 4.9 でも動作する (非推奨警告のみ) ためそのまま使用
  - seed の追加: LightGBMTunerCV(optuna_seed=0), optuna TPESampler(seed=0)。XGBRegressor は公式どおり未指定 (既定 random_state=0)

追加の診断 (再現値には影響しない): XGBoost 自身の予測で評価した場合の正解率、目的関数値の一意な値の数。
"""
import time

import lightgbm as lgb
import numpy as np
import optuna
import optuna.integration.lightgbm as olgb
import pandas as pd
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from common import (RESULTS, SEED, env_info, load_official_concat, metrics, official_split, plot_confusion, save_json,
                    savefig, setup_mpl)

optuna.logging.set_verbosity(optuna.logging.WARNING)
df = load_official_concat()
y = df["label"].values
v = TfidfVectorizer(ngram_range=(1, 1), analyzer="char", min_df=0.1)
X = v.fit_transform(df["payload"])
tr, te = official_split(len(df))
X_train, X_test, y_train, y_test = X[tr], X[te], y[tr], y[te]
out = {"env": env_info()}

# ---------------------------------------------------------------- LightGBM (練習問題版)
params = {"objective": "binary", "metric": "binary_logloss", "verbosity": -1, "boosting_type": "gbdt"}
t0 = time.time()
tuner = olgb.LightGBMTunerCV(params, olgb.Dataset(X_train, y_train), folds=StratifiedKFold(n_splits=5),
                             callbacks=[lgb.early_stopping(100, verbose=False)],
                             optuna_seed=SEED, show_progress_bar=False)
tuner.run()
best_params = tuner.best_params
final = {k: best_params[k] for k in ["objective", "metric", "verbosity", "boosting_type", "lambda_l1", "lambda_l2",
                                     "num_leaves", "feature_fraction", "bagging_fraction", "bagging_freq", "min_child_samples"]}
gbm = lgb.train(final, lgb.Dataset(X_train, label=y_train), num_boost_round=100)
preds = gbm.predict(X_test)
pred_labels_lgb = np.rint(preds)
m_lgb = metrics(y_test, pred_labels_lgb)
out["lgbm"] = {"elapsed_sec": time.time() - t0, "best_logloss": tuner.best_score, "best_params": best_params, "test": m_lgb,
               "book_notebook": {"accuracy": 0.9996684, "cm": [[3847, 0], [2, 2183]],
                                 "best_params": {"lambda_l1": 1.6055926159789167e-08, "lambda_l2": 7.66432779011447e-06,
                                                 "num_leaves": 44, "feature_fraction": 0.5, "bagging_fraction": 1.0,
                                                 "bagging_freq": 0}}}
print("LGBM", m_lgb)


# ---------------------------------------------------------------- XGBoost (公式コードを忠実に再現)
def objective(trial):
    eta = trial.suggest_loguniform("eta", 1e-8, 1.0)
    gamma = trial.suggest_loguniform("gamma", 1e-8, 1.0)
    max_depth = trial.suggest_int("max_depth", 1, 20)
    min_child_weight = trial.suggest_loguniform("min_child_weight", 1e-8, 1.0)
    max_delta_step = trial.suggest_loguniform("max_delta_step", 1e-8, 1.0)
    subsample = trial.suggest_uniform("subsample", 0.0, 1.0)
    reg_lambda = trial.suggest_uniform("reg_lambda", 0.0, 1000.0)
    reg_alpha = trial.suggest_uniform("reg_alpha", 0.0, 1000.0)
    regr = xgb.XGBRegressor(eta=eta, gamma=gamma, max_depth=max_depth, min_child_weight=min_child_weight,
                            max_delta_step=max_delta_step, subsample=subsample, reg_lambda=reg_lambda, reg_alpha=reg_alpha)
    regr.fit(X_train, y_train)
    pred = regr.predict(X_test)
    pred_labels = np.rint(preds)  # ← 公式コードのまま: XGBoost の pred ではなく LightGBM の preds を参照
    accuracy = accuracy_score(y_test, pred_labels)
    # 診断用 (目的関数値には使わない): XGBoost 自身の予測での正解率
    trial.set_user_attr("xgb_own_accuracy_rint", float(accuracy_score(y_test, np.clip(np.rint(pred), 0, 1))))
    trial.set_user_attr("xgb_pred_min", float(pred.min()))
    trial.set_user_attr("xgb_pred_max", float(pred.max()))
    return 1 - accuracy


t0 = time.time()
study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=30)
xgb_trials = study.trials_dataframe()
xgb_trials.to_csv(RESULTS / "r4_xgb_trials.csv", index=False)
print("Best params:", study.best_params)

optimised_model = xgb.XGBRegressor(**{k: study.best_params[k] for k in
                                      ["eta", "gamma", "max_depth", "min_child_weight", "max_delta_step", "subsample",
                                       "reg_lambda", "reg_alpha"]})
optimised_model.fit(X_train, y_train)
pred_labels_xgb = optimised_model.predict(X_test)
pred_labels_xgb_round = np.rint(preds)  # ← 公式コードのまま (LightGBM の予測)
m_xgb_book = metrics(y_test, pred_labels_xgb_round)
m_xgb_own = metrics(y_test, np.clip(np.rint(pred_labels_xgb), 0, 1))
preds_ans = pred_labels_lgb * 0.5 + pred_labels_xgb * 0.5
m_ens = metrics(y_test, np.clip(np.rint(preds_ans), 0, 1))
out["xgb"] = {
    "elapsed_sec": time.time() - t0, "n_trials": 30, "best_params": study.best_params,
    "objective_unique_values": sorted(set(np.round(xgb_trials.value, 12))),
    "best_trial_number": study.best_trial.number,
    "test_as_in_book_code(np.rint(preds)=LightGBM)": m_xgb_book,
    "test_xgb_own_predictions(diagnostic)": m_xgb_own,
    "accuracy_xgb_own_official_formula": float(accuracy_score(y_test, np.rint(pred_labels_xgb))),
    "xgb_pred_range": [float(pred_labels_xgb.min()), float(pred_labels_xgb.max())],
    "xgb_own_accuracy_over_trials": {"min": float(xgb_trials["user_attrs_xgb_own_accuracy_rint"].min()),
                                     "max": float(xgb_trials["user_attrs_xgb_own_accuracy_rint"].max())},
    "book_notebook": {"accuracy": 0.9996684, "cm": [[3847, 0], [2, 2183]], "objective_value_all_trials": 0.0003315649867373649},
}
out["ensemble"] = {
    "test": m_ens,
    "n_decisions_changed_vs_lgbm_alone": int((np.rint(preds_ans) != pred_labels_lgb).sum()),
    "n_preds_ans_exactly_0.5": int(np.isclose(preds_ans, 0.5).sum()),
    # 公式コードと同じ計算 (クリップなし)。np.rint が 0/1 以外を返した行は不正解として数えられる
    "accuracy_official_formula": float(accuracy_score(y_test, np.rint(preds_ans))),
    "n_rint_outside_0_1": int((~np.isin(np.rint(preds_ans), [0, 1])).sum()),
    "book_notebook": {"accuracy": 0.9996684, "cm": [[3847, 0], [2, 2183]]},
}
print("XGB(book code)", m_xgb_book)
print("XGB(own preds)", m_xgb_own, out["xgb"]["xgb_pred_range"])
print("Ensemble", m_ens, out["ensemble"]["n_decisions_changed_vs_lgbm_alone"])

plt = setup_mpl()
fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
for ax, (t, mm) in zip(axes, [("LightGBM (practice)", m_lgb), ("XGBoost as printed in book code\n(= np.rint(LightGBM preds))", m_xgb_book),
                              ("XGBoost own predictions\n(diagnostic)", m_xgb_own), ("Ensemble 0.5*LGB+0.5*XGB", m_ens)]):
    plot_confusion(ax, [[mm["tn"], mm["fp"]], [mm["fn"], mm["tp"]]], f"{t}\nacc={mm['accuracy']:.5%}")
fig.tight_layout()
savefig(fig, "r4_ensemble_confusion")
save_json(out, "r4_ensemble.json")
