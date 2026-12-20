"""E4: 特徴量 (手動3特徴 / 文字Unigram TF-IDF) × 分類器 (決定木 / LightGBM) の 2x2 統制実験。

全条件で統一:
  - データ: norm+sqli 30,156行、公式の分割 (random_state=101, test 20%)
  - CV: 訓練側で StratifiedKFold(5, shuffle=True, random_state=42)、前処理は Pipeline で fold 内 fit
  - 目的関数: CV 正解率平均を maximize、TPESampler(seed=0)、各条件 N_TRIALS 回 (models.py)
  - 探索空間: DT は書籍と同じ (criterion, max_depth)、LightGBM は models.suggest_lgbm (7次元)
  - テストデータは選ばれた設定で1回だけ評価
追加: 選ばれたハイパーパラメータを固定し、層化ランダム分割 (seed 0-4) で再学習・評価してばらつきを見る。
参照行: E3 の閉じ括弧ルール。
"""
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate, train_test_split

from common import (C_NORM, C_SQLI, RESULTS, env_info, load_official_concat, metrics, official_split, plot_confusion, save_json,
                    savefig, setup_mpl)
from models import N_TRIALS, cv_splitter, make_pipeline, tune_pipeline

df = load_official_concat()
text, y = df["payload"].values, df["label"].values
tr, te = official_split(len(df))
CONDS = [("manual", "dt"), ("manual", "lgbm"), ("tfidf", "dt"), ("tfidf", "lgbm")]
rows, best, cms = [], {}, {}

for feat, clf in CONDS:
    name = f"{feat}+{clf}"
    t0 = time.time()
    study = tune_pipeline(feat, clf, text[tr], y[tr])
    tune_sec = time.time() - t0
    study.trials_dataframe().to_csv(RESULTS / f"e4_trials_{name}.csv", index=False)
    params = study.best_params
    best[name] = params
    cv = cross_validate(make_pipeline(feat, clf, params), text[tr], y[tr], cv=cv_splitter(),
                        scoring=["accuracy", "f1", "precision", "recall"], n_jobs=5)
    pipe = make_pipeline(feat, clf, params).fit(text[tr], y[tr])
    pred = pipe.predict(text[te])
    m = metrics(y[te], pred)
    cms[name] = m
    pd.DataFrame({"payload": text[te][pred != y[te]], "label": y[te][pred != y[te]], "pred": pred[pred != y[te]]}).to_csv(
        RESULTS / f"e4_misclassified_{name}.csv", index=False)
    rows.append({"condition": name, "features": feat, "classifier": clf, "n_trials": N_TRIALS, "tune_sec": tune_sec,
                 "best_params": str(params), "cv_accuracy_mean": cv["test_accuracy"].mean(), "cv_accuracy_std": cv["test_accuracy"].std(),
                 "cv_f1_mean": cv["test_f1"].mean(), **{f"test_{k}": v for k, v in m.items()}})
    print(rows[-1])

# 参照: ルール
rule_pred = np.array([1 if ")" in s else 0 for s in text[te]])
m = metrics(y[te], rule_pred)
cms["rule ')'"] = m
rule_cv = [metrics(y[tr][b], [1 if ")" in s else 0 for s in text[tr][b]])["accuracy"] for _, b in cv_splitter().split(text[tr], y[tr])]
rows.append({"condition": "rule ')' (E3)", "features": "close_paren", "classifier": "rule", "n_trials": 0, "tune_sec": 0,
             "best_params": "-", "cv_accuracy_mean": np.mean(rule_cv), "cv_accuracy_std": np.std(rule_cv),
             **{f"test_{k}": v for k, v in m.items()}})
res = pd.DataFrame(rows)
res.to_csv(RESULTS / "e4_controlled.csv", index=False)
print(res[["condition", "cv_accuracy_mean", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_fpr", "test_fp", "test_fn"]].to_string())

# ---------------------------------------------------------------- 固定ハイパーパラメータで分割seedを変える
rep = []
for seed in range(5):
    a, b = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=seed)
    for feat, clf in CONDS:
        name = f"{feat}+{clf}"
        p = make_pipeline(feat, clf, best[name]).fit(text[a], y[a]).predict(text[b])
        rep.append({"split_seed": seed, "condition": name, **metrics(y[b], p)})
    rep.append({"split_seed": seed, "condition": "rule ')' (E3)", **metrics(y[b], [1 if ")" in s else 0 for s in text[b]])})
rep = pd.DataFrame(rep)
rep.to_csv(RESULTS / "e4_split_seeds.csv", index=False)
rep_sum = rep.groupby("condition").agg(acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"), f1_mean=("f1", "mean"),
                                       fpr_mean=("fpr", "mean"), fp_mean=("fp", "mean"), fn_mean=("fn", "mean")).reset_index()
print(rep_sum.to_string())
save_json({"env": env_info(), "n_trials_per_condition": N_TRIALS, "split_seed": 101, "cv": "StratifiedKFold(5, shuffle, rs=42)",
           "objective": "mean CV accuracy (maximize)", "best_params": best, "results": res.to_dict(orient="records"),
           "split_seed_robustness": rep_sum.to_dict(orient="records")}, "e4_controlled.json")
save_json(best, "e4_best_params.json")

# ---------------------------------------------------------------- figures
plt = setup_mpl()
fig, axes = plt.subplots(1, 5, figsize=(17, 3.4))
for ax, (n, mm) in zip(axes, cms.items()):
    plot_confusion(ax, [[mm["tn"], mm["fp"]], [mm["fn"], mm["tp"]]], f"{n}\nacc={mm['accuracy']:.4%}")
fig.tight_layout()
savefig(fig, "e4_confusion")

fig, ax = plt.subplots(figsize=(7, 3.4))
order = ["rule ')' (E3)", "manual+dt", "manual+lgbm", "tfidf+dt", "tfidf+lgbm"]
r = res.set_index("condition").loc[order]
yy = np.arange(len(order))
ax.barh(yy - 0.18, r.test_fn, height=0.34, color=C_SQLI, label="FN (missed SQLi)")
ax.barh(yy + 0.18, r.test_fp, height=0.34, color=C_NORM, label="FP (false alarm)")
for i, (fn, fp, acc) in enumerate(zip(r.test_fn, r.test_fp, r.test_accuracy)):
    ax.text(fn + 2, i - 0.18, f"{int(fn)}", va="center", fontsize=8)
    ax.text(fp + 2, i + 0.18, f"{int(fp)}", va="center", fontsize=8)
    ax.text(ax.get_xlim()[1] if False else 215, i, f"acc {acc:.2%}", va="center", fontsize=8, color="#666666")
ax.set_yticks(yy, order)
ax.invert_yaxis()
ax.set_xlim(0, 240)
ax.set_xlabel("Errors on official test split (n=6,032)")
ax.set_title(f"E4: features x classifier (same split / CV / {N_TRIALS} trials each)")
ax.legend(loc="lower right")
ax.grid(axis="y", visible=False)
fig.tight_layout()
savefig(fig, "e4_errors")
