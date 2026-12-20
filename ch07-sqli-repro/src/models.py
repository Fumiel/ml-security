"""E2/E4/E5/E6 で共通に使うモデル定義・探索空間・Optuna 探索。

公平性のための統一条件:
  - CV: StratifiedKFold(n_splits=5, shuffle=True, random_state=42) を訓練データ内でのみ使用
  - 目的関数: CV 正解率の平均, direction='maximize'
  - 予算: 各条件 N_TRIALS 回 (TPESampler(seed=0))
  - 前処理 (TF-IDF) は Pipeline 内で各 fold の訓練部分のみに fit
"""
from __future__ import annotations

import numpy as np
import optuna
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from common import CV_SEED, H_entropy, SEED

N_TRIALS = 40
LGBM_THREADS = 1  # fold 並列 (n_jobs=5) と併用するため1スレッド
VEC_OPTS = {"ngram_range": (1, 1), "analyzer": "char", "min_df": 0.1}  # 書籍と同じ


class ManualFeatures(BaseEstimator, TransformerMixin):
    """payload 文字列 -> [length, entropy, closing_parenthesis] (書籍の3特徴量)。

    length は len(payload) で計算する (CSV の length 列とは 15 行で不一致があるため; E4 以降で使用)。
    学習するパラメータはない (データリークの余地なし)。
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = list(X)
        return np.array([[len(s), H_entropy(s), 1 if ")" in s else 0] for s in X], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(["length", "entropy", "closing_parenthesis"])


def make_features(kind: str):
    if kind == "manual":
        return ManualFeatures()
    if kind == "tfidf":
        return TfidfVectorizer(**VEC_OPTS)
    raise ValueError(kind)


def suggest_dt(trial):
    # 書籍と同じ探索空間
    return {"criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
            "max_depth": trial.suggest_int("max_depth", 1, 64)}


def suggest_lgbm(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 500, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 2, 256, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }


def make_clf(kind: str, params: dict):
    if kind == "dt":
        return DecisionTreeClassifier(**params, random_state=SEED)
    if kind == "lgbm":
        return LGBMClassifier(objective="binary", subsample_freq=1, random_state=SEED, n_jobs=LGBM_THREADS,
                              verbosity=-1, **params)
    raise ValueError(kind)


SUGGEST = {"dt": suggest_dt, "lgbm": suggest_lgbm}


def make_pipeline(feat: str, clf: str, params: dict) -> Pipeline:
    return Pipeline([("features", make_features(feat)), ("clf", make_clf(clf, params))])


def cv_splitter():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)


def tune(objective_fn, n_trials=N_TRIALS, seed=SEED):
    """objective_fn(trial) -> CV正解率 を maximize。study を返す。"""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective_fn, n_trials=n_trials)
    return study


def tune_pipeline(feat, clf, X_text, y, n_trials=N_TRIALS, seed=SEED):
    """Pipeline (前処理を fold 内で fit) で CV 正解率を最大化。"""

    def obj(trial):
        pipe = make_pipeline(feat, clf, SUGGEST[clf](trial))
        return cross_val_score(pipe, X_text, y, cv=cv_splitter(), scoring="accuracy", n_jobs=5).mean()

    return tune(obj, n_trials, seed)
