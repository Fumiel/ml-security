"""Phase 1 (4): 手動特徴量 (length, entropy, closing_parenthesis) + 決定木の再現。

R4a: Chapter7.ipynb セル19-20 の条件
     - cross_validate(既定 cv=5 = 非シャッフルの StratifiedKFold), scoring='accuracy', n_jobs=-1
     - optuna.create_study()  ← 既定の direction='minimize' のまま (書籍どおり)
     - study.optimize(timeout=60)
R4b: Chapter7_Practice.ipynb セル18-19 の条件
     - StratifiedKFold(5, shuffle=True, random_state=42), scoring='neg_log_loss'
     - optuna.create_study() (minimize) , timeout=60

公式コードからの変更点 (記録用):
     - TPESampler(seed=0) と DecisionTreeClassifier(random_state=0) を追加 (公式は未指定)
     - optuna のログを抑制し、試行履歴を CSV に保存
注意: 本スクリプトは「書籍の再現条件」であり、テストデータを使ったモデル選択はしていないが
      最適化方向の誤りを含む。修正版は e1_optuna_direction.py を参照。
"""
import sys
import time

import numpy as np
import optuna
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

from common import (CV_SEED, MANUAL_FEATURES, RESULTS, SEED, env_info, load_official_concat, metrics,
                    official_split, plot_confusion, save_json, savefig, setup_mpl)

optuna.logging.set_verbosity(optuna.logging.WARNING)
TIMEOUT = int(sys.argv[1]) if len(sys.argv) > 1 else 60

df = load_official_concat()
X_all, y_all = df[MANUAL_FEATURES], df["label"].values
tr, te = official_split(len(df))
X_train, X_test, y_train, y_test = X_all.iloc[tr], X_all.iloc[te], y_all[tr], y_all[te]


class Objective_DTC:
    def __init__(self, X, y, cv, scoring):
        self.X, self.y, self.cv, self.scoring = X, y, cv, scoring

    def __call__(self, trial):
        params = {
            "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
            "max_depth": trial.suggest_int("max_depth", 1, 64),
        }
        model = DecisionTreeClassifier(**params, random_state=SEED)
        scores = cross_validate(model, X=self.X, y=self.y, cv=self.cv, scoring=self.scoring, n_jobs=-1)
        return scores["test_score"].mean()


runs = {
    "R4a_chapter7": dict(cv=None, scoring="accuracy",  # cv=None -> cross_validate の既定 5-fold
                         book_notebook={"best_params": {"criterion": "entropy", "max_depth": 1},
                                        "accuracy": 0.9671751, "cm": [[3847, 0], [198, 1987]]}),
    "R4b_practice": dict(cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED), scoring="neg_log_loss",
                         book_notebook={"best_params": {"criterion": "entropy", "max_depth": 39},
                                        "accuracy": 0.9829244, "cm": [[3813, 34], [69, 2116]]}),
}
out = {"env": env_info(), "split": {"seed": 101, "test_size": 0.2, "n_train": len(tr), "n_test": len(te)},
       "timeout_sec": TIMEOUT}
plt = setup_mpl()
fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
for ax, (name, cfg) in zip(axes, runs.items()):
    t0 = time.time()
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))  # direction: 既定 (minimize)
    study.optimize(Objective_DTC(X_train, y_train, cfg["cv"], cfg["scoring"]), timeout=TIMEOUT)
    hist = study.trials_dataframe()
    hist.to_csv(RESULTS / f"r2_{name}_trials.csv", index=False)
    model = DecisionTreeClassifier(**study.best_params, random_state=SEED).fit(X_train, y_train)
    pred = model.predict(X_test)
    m = metrics(y_test, pred)
    out[name] = {
        "direction": study.direction.name, "scoring": cfg["scoring"], "n_trials": len(study.trials),
        "elapsed_sec": time.time() - t0, "best_params": study.best_params, "best_cv_value": study.best_value,
        "cv_value_range": [float(hist.value.min()), float(hist.value.max())],
        "tree_depth": int(model.get_depth()), "n_leaves": int(model.get_n_leaves()),
        "test": m, "book_notebook": cfg["book_notebook"],
    }
    if model.get_depth() == 1:
        out[name]["root_split"] = {"feature": MANUAL_FEATURES[model.tree_.feature[0]], "threshold": float(model.tree_.threshold[0])}
    print(name, out[name]["best_params"], f"trials={len(study.trials)}", f"acc={m['accuracy']:.5%}", m["tn"], m["fp"], m["fn"], m["tp"])
    plot_confusion(ax, [[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
                   f"{name}\n{study.best_params}\nacc={m['accuracy']:.5%}")
fig.tight_layout()
savefig(fig, "r2_dt_confusion")

# 差異調査: 公式コードは DecisionTreeClassifier に random_state を与えていない。
# 深い木 (R4b の best_params) では同値分割の選択が乱数に依存するため、random_state 0..49 で結果の幅を調べる。
import pandas as pd

rows = []
for rs in range(50):
    p = DecisionTreeClassifier(**out["R4b_practice"]["best_params"], random_state=rs).fit(X_train, y_train).predict(X_test)
    rows.append({"random_state": rs, **metrics(y_test, p)})
sweep = pd.DataFrame(rows)
sweep.to_csv(RESULTS / "r2_R4b_random_state_sweep.csv", index=False)
out["R4b_random_state_sweep"] = {
    "accuracy_min": float(sweep.accuracy.min()), "accuracy_max": float(sweep.accuracy.max()),
    "book_cm_reproduced_by_random_state": sweep[(sweep.fp == 34) & (sweep.fn == 69)].random_state.tolist(),
}
print(out["R4b_random_state_sweep"])
save_json(out, "r2_dt.json")
