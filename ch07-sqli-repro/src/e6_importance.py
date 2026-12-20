"""E6: 特徴量重要度と、閉じ括弧への依存度の確認。

対象モデル (公式分割 rs=101 の訓練側で学習, E4 の最良ハイパーパラメータ):
  manual+dt, manual+lgbm, tfidf+dt, tfidf+lgbm
  + 書籍再現モデル: R4a の決定木 (entropy, depth=1) / R3 の LightGBM (results/models/r3_lgbm_book.txt)
指標:
  - 木モデルの不純度ベース重要度 (DT: feature_importances_, LightGBM: gain と split)
  - テストデータ上の Permutation importance (正解率の低下, n_repeats=10) ※解釈のためだけに使用し、モデル選択には使わない
  - アブレーション: ')' を入力から除いた場合 / '(' と ')' を除いた場合 (同じハイパーパラメータで再学習)
  - テスト SQLi を ')' の有無で分けた Recall
重要度は「モデルが分割にどの特徴を使ったか」を示すだけで、攻撃の意味の理解を示すものではない。
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from common import (C_NORM, C_SQLI, MANUAL_FEATURES, RESULTS, SEED, env_info, load_official_concat, metrics, official_split,
                    save_json, savefig, setup_mpl)
from models import VEC_OPTS, ManualFeatures, make_clf, make_pipeline

df = load_official_concat()
text, y = df["payload"].values, df["label"].values
tr, te = official_split(len(df))
best = json.loads((RESULTS / "e4_best_params.json").read_text())
has_paren_te = np.array([")" in s for s in text[te]])
out = {"env": env_info()}
imp_rows = []

for cond in ["manual+dt", "manual+lgbm", "tfidf+dt", "tfidf+lgbm"]:
    feat, clf = cond.split("+")
    pipe = make_pipeline(feat, clf, best[cond]).fit(text[tr], y[tr])
    names = pipe[0].get_feature_names_out()
    model = pipe[-1]
    Xt_te = pipe[0].transform(text[te])
    Xt_te = Xt_te.toarray() if hasattr(Xt_te, "toarray") else Xt_te
    if clf == "dt":
        imp = {"impurity": model.feature_importances_}
    else:
        b = model.booster_
        g, s = b.feature_importance("gain"), b.feature_importance("split")
        imp = {"gain": g / g.sum(), "split": s / s.sum()}
    pi = permutation_importance(model, Xt_te, y[te], scoring="accuracy", n_repeats=10, random_state=SEED, n_jobs=1)
    imp["perm_acc_drop"] = pi.importances_mean
    for k, v in imp.items():
        for n, val in zip(names, v):
            imp_rows.append({"model": cond, "kind": k, "feature": n, "value": float(val)})
    pred = model.predict(Xt_te)
    out[cond] = {
        "test": metrics(y[te], pred),
        "recall_sqli_with_paren": float(pred[(y[te] == 1) & has_paren_te].mean()),
        "recall_sqli_without_paren": float(pred[(y[te] == 1) & ~has_paren_te].mean()),
        "n_sqli_with_paren": int(((y[te] == 1) & has_paren_te).sum()), "n_sqli_without_paren": int(((y[te] == 1) & ~has_paren_te).sum()),
    }
    print(cond, out[cond])

# 書籍再現モデル
dt_book = DecisionTreeClassifier(criterion="entropy", max_depth=1, random_state=SEED).fit(df[MANUAL_FEATURES].iloc[tr], y[tr])
for n, val in zip(MANUAL_FEATURES, dt_book.feature_importances_):
    imp_rows.append({"model": "book_dt(depth1)", "kind": "impurity", "feature": n, "value": float(val)})
book_lgb = RESULTS / "models" / "r3_lgbm_book.txt"
if book_lgb.exists():
    b = lgb.Booster(model_file=str(book_lgb))
    names = TfidfVectorizer(**VEC_OPTS).fit(text).get_feature_names_out()  # 書籍どおり全データ fit の語彙
    for kind in ["gain", "split"]:
        v = b.feature_importance(kind)
        for n, val in zip(names, v / v.sum()):
            imp_rows.append({"model": "book_lgbm(R3)", "kind": kind, "feature": n, "value": float(val)})
imp = pd.DataFrame(imp_rows)
imp.to_csv(RESULTS / "e6_importances.csv", index=False)

top = {}
for (m, k), g in imp.groupby(["model", "kind"]):
    gg = g.sort_values("value", ascending=False).head(10)
    top[f"{m}|{k}"] = [(r.feature, round(r.value, 4)) for r in gg.itertuples()]
    rank = g.sort_values("value", ascending=False).feature.tolist()
    top[f"{m}|{k}|rank_of_close_paren"] = rank.index(")") + 1 if ")" in rank else (rank.index("closing_parenthesis") + 1 if "closing_parenthesis" in rank else None)
out["top_importances"] = top
for k, v in top.items():
    print(k, v)


# ---------------------------------------------------------------- ablation
def strip_chars(chars):
    def pre(s):
        s = s.lower()
        for c in chars:
            s = s.replace(c, "")
        return s
    return pre


class ManualNoParen(ManualFeatures):
    def transform(self, X):
        return super().transform(X)[:, :2]

    def get_feature_names_out(self, input_features=None):
        return np.array(["length", "entropy"])


abl = []
for cond in ["tfidf+dt", "tfidf+lgbm"]:
    clf = cond.split("+")[1]
    for label, chars in [("full", ""), ("without ')'", ")"), ("without '(' and ')'", "()")]:
        vec = TfidfVectorizer(**VEC_OPTS, preprocessor=strip_chars(chars)) if chars else TfidfVectorizer(**VEC_OPTS)
        pipe = Pipeline([("features", vec), ("clf", make_clf(clf, best[cond]))]).fit(text[tr], y[tr])
        p = pipe.predict(text[te])
        abl.append({"model": cond, "ablation": label, "n_features": len(pipe[0].vocabulary_), **metrics(y[te], p)})
for cond in ["manual+dt", "manual+lgbm"]:
    clf = cond.split("+")[1]
    for label, fe in [("full", ManualFeatures()), ("without closing_parenthesis", ManualNoParen())]:
        p = Pipeline([("features", fe), ("clf", make_clf(clf, best[cond]))]).fit(text[tr], y[tr]).predict(text[te])
        abl.append({"model": cond, "ablation": label, "n_features": 3 if label == "full" else 2, **metrics(y[te], p)})
abl = pd.DataFrame(abl)
abl.to_csv(RESULTS / "e6_ablation.csv", index=False)
print(abl[["model", "ablation", "n_features", "accuracy", "recall", "fpr", "fp", "fn"]].to_string())
out["ablation"] = abl.to_dict(orient="records")
save_json(out, "e6_importance.json")

# ---------------------------------------------------------------- figures
plt = setup_mpl()
panels = [("manual+dt", "impurity"), ("manual+lgbm", "gain"), ("tfidf+dt", "impurity"), ("tfidf+lgbm", "gain"),
          ("tfidf+lgbm", "split"), ("tfidf+lgbm", "perm_acc_drop")]
if book_lgb.exists():
    panels[4] = ("book_lgbm(R3)", "gain")
fig, axes = plt.subplots(2, 3, figsize=(13, 6.4))
for ax, (m, k) in zip(axes.ravel(), panels):
    g = imp[(imp.model == m) & (imp.kind == k)].sort_values("value", ascending=False).head(12)[::-1]
    col = [C_SQLI if f in (")", "closing_parenthesis") else C_NORM for f in g.feature]
    labels = [repr(f) if len(f) == 1 else f for f in g.feature]
    ax.barh(labels, g.value, color=col, height=0.65)
    ax.set_title(f"{m} — {k}", fontsize=10)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("share of total" if k != "perm_acc_drop" else "accuracy drop (test, 10 repeats)", fontsize=8)
fig.suptitle("E6: feature importance (orange = closing parenthesis). Importance shows what the trees split on, not 'understanding'.",
             y=1.01, fontsize=10)
fig.tight_layout()
savefig(fig, "e6_importance")

fig, ax = plt.subplots(figsize=(7.5, 3.6))
lab = [f"{r.model} | {r.ablation}" for r in abl.itertuples()]
yy = np.arange(len(abl))
ax.barh(yy - 0.18, abl.fn, height=0.34, color=C_SQLI, label="FN")
ax.barh(yy + 0.18, abl.fp, height=0.34, color=C_NORM, label="FP")
for i, r in enumerate(abl.itertuples()):
    ax.text(max(r.fn, r.fp) + 2, i, f"acc {r.accuracy:.2%}", va="center", fontsize=8, color="#666666")
ax.set_yticks(yy, lab, fontsize=8)
ax.invert_yaxis()
ax.set_xlim(0, max(abl.fn.max(), abl.fp.max()) * 1.35)
ax.set_xlabel("Errors on official test split (n=6,032)")
ax.set_title("E6: ablation of parenthesis information (same hyperparameters)")
ax.legend(loc="lower right")
ax.grid(axis="y", visible=False)
fig.tight_layout()
savefig(fig, "e6_ablation")
