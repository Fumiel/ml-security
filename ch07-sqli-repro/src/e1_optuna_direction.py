"""E1: Optuna の最適化方向 (minimize=公式 / maximize=修正) の比較。

統一する条件:
  - データ: 公式の手動特徴量 (length, entropy, closing_parenthesis)、公式の分割 (random_state=101, test 20%)
  - 探索空間: criterion in {gini, entropy}, max_depth in [1, 64] (公式どおり)
  - 予算: n_trials=50 (公式の timeout=60 は計算機速度に依存するため固定試行数に変更) × sampler seed 0..4
  - 目的関数は2種:
      A) Chapter7: cross_validate(既定 cv=5), scoring='accuracy'
      B) Practice: StratifiedKFold(5, shuffle, rs=42), scoring='neg_log_loss'
  - 変更するのは create_study(direction=...) のみ
テストデータはモデル選択に使わず、選ばれたパラメータを訓練データ全体で再学習して1回だけ評価する。
また探索空間が小さい (128通り) ため全探索で CV スコアの地形を描き、どこが選ばれたかを示す。
"""
import time

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

from common import (C_NORM, C_SQLI, CV_SEED, MANUAL_FEATURES, RESULTS, SEED, TEXT2, env_info, load_official_concat,
                    metrics, official_split, save_json, savefig, setup_mpl)

optuna.logging.set_verbosity(optuna.logging.WARNING)
N_TRIALS = 50
SEEDS = [0, 1, 2, 3, 4]

df = load_official_concat()
X, y = df[MANUAL_FEATURES], df["label"].values
tr, te = official_split(len(df))
X_train, X_test, y_train, y_test = X.iloc[tr], X.iloc[te], y[tr], y[te]

OBJ = {
    "A_accuracy(ch7)": dict(cv=None, scoring="accuracy"),
    "B_neg_log_loss(practice)": dict(cv=StratifiedKFold(5, shuffle=True, random_state=CV_SEED), scoring="neg_log_loss"),
}


def cv_score(params, cfg):
    model = DecisionTreeClassifier(**params, random_state=SEED)
    return cross_validate(model, X_train, y_train, cv=cfg["cv"], scoring=cfg["scoring"], n_jobs=-1)["test_score"].mean()


# ---------------- 1) 全探索で地形を求める (128通り)
grid = []
for oname, cfg in OBJ.items():
    for crit in ["gini", "entropy"]:
        for d in range(1, 65):
            grid.append({"objective": oname, "criterion": crit, "max_depth": d, "cv_score": cv_score({"criterion": crit, "max_depth": d}, cfg)})
grid = pd.DataFrame(grid)
grid.to_csv(RESULTS / "e1_grid_landscape.csv", index=False)

# ---------------- 2) Optuna: direction のみ変更
rows = []
for oname, cfg in OBJ.items():
    for direction in ["minimize", "maximize"]:
        for seed in SEEDS:
            t0 = time.time()
            study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=seed))
            study.optimize(lambda t: cv_score({"criterion": t.suggest_categorical("criterion", ["gini", "entropy"]),
                                               "max_depth": t.suggest_int("max_depth", 1, 64)}, cfg), n_trials=N_TRIALS)
            model = DecisionTreeClassifier(**study.best_params, random_state=SEED).fit(X_train, y_train)
            m = metrics(y_test, model.predict(X_test))
            rows.append({"objective": oname, "direction": direction, "condition": "official" if direction == "minimize" else "fixed",
                         "sampler_seed": seed, "n_trials": N_TRIALS, "elapsed_sec": time.time() - t0,
                         "best_criterion": study.best_params["criterion"], "best_max_depth": study.best_params["max_depth"],
                         "best_cv_value": study.best_value, **{f"test_{k}": v for k, v in m.items()}})
            print(oname, direction, seed, study.best_params, f"{m['accuracy']:.5f}", m["fp"], m["fn"])
res = pd.DataFrame(rows)
res.to_csv(RESULTS / "e1_optuna_direction.csv", index=False)
summary = (res.groupby(["objective", "direction"])
           .agg(best_max_depth=("best_max_depth", lambda s: sorted(s.tolist())), best_cv_mean=("best_cv_value", "mean"),
                test_acc_mean=("test_accuracy", "mean"), test_acc_min=("test_accuracy", "min"), test_acc_max=("test_accuracy", "max"),
                test_f1_mean=("test_f1", "mean"), test_fpr_mean=("test_fpr", "mean"), test_fn_mean=("test_fn", "mean"),
                test_fp_mean=("test_fp", "mean")).reset_index())
print(summary.to_string())
save_json({"env": env_info(), "n_trials": N_TRIALS, "sampler_seeds": SEEDS, "split_seed": 101, "cv_seed_B": CV_SEED,
           "summary": summary.to_dict(orient="records"),
           "grid_best": grid.loc[grid.groupby("objective").cv_score.idxmax()].to_dict(orient="records"),
           "grid_worst": grid.loc[grid.groupby("objective").cv_score.idxmin()].to_dict(orient="records")},
          "e1_optuna_direction.json")

# ---------------- figure
plt = setup_mpl()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, oname in zip(axes, OBJ):
    g = grid[grid.objective == oname]
    for crit, c in [("gini", "#999999"), ("entropy", "#191919")]:
        gg = g[g.criterion == crit]
        ax.plot(gg.max_depth, gg.cv_score, color=c, lw=1.5, label=f"criterion={crit}")
    r = res[res.objective == oname]
    for direction, c, mk in [("minimize", C_SQLI, "v"), ("maximize", C_NORM, "^")]:
        rr = r[r.direction == direction]
        ax.scatter(rr.best_max_depth, rr.best_cv_value, s=70, color=c, marker=mk, zorder=5, edgecolor="white", linewidth=1,
                   label=f"Optuna best ({direction}{' = book' if direction == 'minimize' else ' = fixed'})")
    ax.set_xlabel("max_depth")
    ax.set_ylabel("mean CV " + ("accuracy" if "accuracy" in oname else "neg_log_loss"))
    ax.set_title(("Chapter 7: CV accuracy" if "accuracy" in oname else "Practice: CV neg_log_loss") + " (5 seeds x 50 trials)")
    ax.legend(fontsize=8, loc="lower right" if "accuracy" in oname else "center right")
fig.tight_layout()
savefig(fig, "e1_landscape")
