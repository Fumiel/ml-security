"""E5: データセットの偏り (重複・類似攻撃文字列・生成元) と分割方法による汎化性能の違い。

1. 完全一致の重複: 各CSV内、norm+sqli 結合データ内、元の train/test 間、公式のランダム分割 (rs=101) の train/test 間
2. 類似文字列: common.template() / core() による正規化キーで、テスト側のキーが訓練側にも現れる割合
   + 文字3-gram TF-IDF (訓練側で fit) のコサイン類似度で、各テスト行の訓練側最近傍類似度
3. 分割方法の比較 (ハイパーパラメータは E4 の最良値で固定; 再探索はしない):
   - random      : 公式分割 rs=101 + 層化ランダム分割 seed 0-4
   - group       : StratifiedGroupKFold(5, shuffle, seed) の fold0 をテスト (group_key で同一グループを同じ側へ)
   - original    : 元データの payload_train.csv -> payload_test.csv
   - lexical OOD : payload_train.csv で学習 -> payload_test_lexical.csv (norm 自然文 vs sql-syntax SQL文) で評価
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from common import (C_NORM, C_SQLI, C_THIRD, RESULTS, core, env_info, group_key, load_official_concat, metrics, official_split,
                    read_raw, save_json, savefig, setup_mpl, template)
from models import make_pipeline

df = load_official_concat()
text, y = df["payload"].values, df["label"].values
df["template"] = df.payload.map(template)
df["core"] = df.payload.map(core)
df["group"] = [group_key(p, a) for p, a in zip(df.payload, df.attack_type)]
out = {"env": env_info()}

# ---------------------------------------------------------------- 1. exact duplicates
dup = {}
for f in ["payload_full", "payload_train", "payload_test"]:
    d = read_raw(f)
    dup[f] = {"rows": len(d), "unique_payloads": int(d.payload.nunique()), "duplicate_rows": int(d.payload.duplicated().sum()),
              "duplicate_rows_by_attack_type": d[d.payload.duplicated(keep=False)].attack_type.value_counts().to_dict(),
              "payloads_with_conflicting_attack_type": int((d.groupby("payload").attack_type.nunique() > 1).sum())}
dup["norm+sqli_concat"] = {"rows": len(df), "unique_payloads": int(df.payload.nunique()),
                           "duplicate_rows": int(df.payload.duplicated().sum())}
tr_o, te_o = df[df.orig_split == "train"], df[df.orig_split == "test"]
dup["original_split_overlap"] = {"test_rows_with_exact_payload_in_train": int(te_o.payload.isin(set(tr_o.payload)).sum())}
tr, te = official_split(len(df))
dup["official_random_split_overlap"] = {"test_rows_with_exact_payload_in_train": int(pd.Series(text[te]).isin(set(text[tr])).sum())}
full = read_raw("payload_full")
both = pd.concat([read_raw("payload_train"), read_raw("payload_test")])
dup["full_vs_train+test"] = {"full_rows": len(full), "train+test_rows": len(both),
                             "same_multiset": bool(sorted(full.payload) == sorted(both.payload))}
out["exact_duplicates"] = dup
print(dup)


# ---------------------------------------------------------------- 2. similar strings (normalized keys)
def key_overlap(train_idx, test_idx, key):
    s_tr = set(df[key].values[train_idx])
    r = {}
    for c, lab in [("norm", 0), ("sqli", 1)]:
        m = y[test_idx] == lab
        r[c] = float(np.mean([k in s_tr for k in df[key].values[test_idx][m]]))
    return r


keys = {}
for key in ["template", "core", "group"]:
    keys[key] = {
        "n_unique_by_class": df.groupby("attack_type")[key].nunique().to_dict(),
        "largest_groups_sqli": df[df.attack_type == "sqli"][key].value_counts().head(10).to_dict(),
        "largest_groups_norm": df[df.attack_type == "norm"][key].value_counts().head(5).to_dict(),
        "share_test_rows_key_seen_in_train(official_random_split)": key_overlap(tr, te, key),
        "share_test_rows_key_seen_in_train(original_split)": key_overlap(np.where(df.orig_split == "train")[0],
                                                                         np.where(df.orig_split == "test")[0], key),
    }
out["normalized_keys"] = keys
print({k: v["share_test_rows_key_seen_in_train(official_random_split)"] for k, v in keys.items()})


def nn_similarity(train_idx, test_idx):
    """テスト各行について、訓練側の同クラス行との最大コサイン類似度 (文字3-gram TF-IDF, 訓練側で fit)。"""
    v = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), min_df=1).fit(text[train_idx])
    A, B = v.transform(text[train_idx]), v.transform(text[test_idx])
    sims = np.zeros(len(test_idx))
    for lab in [0, 1]:
        tr_rows = np.where(y[train_idx] == lab)[0]
        te_rows = np.where(y[test_idx] == lab)[0]
        At = A[tr_rows].T.tocsc()
        for i in range(0, len(te_rows), 1000):
            blk = te_rows[i:i + 1000]
            sims[blk] = (B[blk] @ At).max(axis=1).toarray().ravel()
    return sims


def sgkf_split(seed):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    a, b = next(sgkf.split(text, y, groups=df["group"].values))
    return a, b


sim_rows = []
for name, (a, b) in {"random(official rs=101)": (tr, te), "group(seed0)": sgkf_split(0)}.items():
    s = nn_similarity(a, b)
    for lab, c in [(0, "norm"), (1, "sqli")]:
        ss = s[y[b] == lab]
        sim_rows.append({"split": name, "class": c, "n_test": int(len(ss)), "median": float(np.median(ss)),
                         "share>=0.9": float(np.mean(ss >= 0.9)), "share>=0.99": float(np.mean(ss >= 0.99)),
                         "share>=0.8": float(np.mean(ss >= 0.8)), "mean": float(ss.mean())})
        np.save(RESULTS / f"e5_nn_sim_{name.split('(')[0]}_{c}.npy", ss)
sim = pd.DataFrame(sim_rows)
sim.to_csv(RESULTS / "e5_nn_similarity.csv", index=False)
print(sim.to_string())
out["nn_similarity"] = sim.to_dict(orient="records")

# ---------------------------------------------------------------- 3. split comparison
best = __import__("json").loads((RESULTS / "e4_best_params.json").read_text())
CONDS = ["manual+dt", "manual+lgbm", "tfidf+dt", "tfidf+lgbm"]


def evaluate(a_text, a_y, b_text, b_y, scheme, seed):
    rows = [{"scheme": scheme, "seed": seed, "condition": "rule ')'", **metrics(b_y, [1 if ")" in s else 0 for s in b_text])}]
    for c in CONDS:
        feat, clf = c.split("+")
        p = make_pipeline(feat, clf, best[c]).fit(a_text, a_y).predict(b_text)
        rows.append({"scheme": scheme, "seed": seed, "condition": c, **metrics(b_y, p)})
    return rows


rows = evaluate(text[tr], y[tr], text[te], y[te], "random_official_rs101", 101)
group_meta = []
for seed in range(5):
    a, b = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=seed)
    rows += evaluate(text[a], y[a], text[b], y[b], "random_stratified", seed)
    a, b = sgkf_split(seed)
    group_meta.append({"seed": seed, "n_train": len(a), "n_test": len(b), "test_sqli_share": float(y[b].mean()),
                       "group_overlap": int(len(set(df.group.values[a]) & set(df.group.values[b])))})
    rows += evaluate(text[a], y[a], text[b], y[b], "group_StratifiedGroupKFold", seed)
o_tr, o_te = (df.orig_split == "train").values, (df.orig_split == "test").values
rows += evaluate(text[o_tr], y[o_tr], text[o_te], y[o_te], "original_train->test", None)
lex = read_raw("payload_test_lexical")
lex = lex[lex.attack_type.isin(["norm", "sql-syntax"])]
y_lex = (lex.attack_type == "sql-syntax").astype(int).values
rows += evaluate(text[o_tr], y[o_tr], lex.payload.values, y_lex, "lexical_OOD(train=original train)", None)
res = pd.DataFrame(rows)
res.to_csv(RESULTS / "e5_split_comparison.csv", index=False)
summary = (res.groupby(["scheme", "condition"], sort=False)
           .agg(n_runs=("accuracy", "size"), acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"), precision=("precision", "mean"),
                recall=("recall", "mean"), f1_mean=("f1", "mean"), fpr_mean=("fpr", "mean"), fp_mean=("fp", "mean"), fn_mean=("fn", "mean"))
           .reset_index())
summary.to_csv(RESULTS / "e5_split_summary.csv", index=False)
print(summary.round(5).to_string())
out["group_split_meta"] = group_meta
out["split_summary"] = summary.to_dict(orient="records")
save_json(out, "e5_dataset_bias.json")

# ---------------------------------------------------------------- figures
plt = setup_mpl()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
bins = np.linspace(0, 1, 41)
for ax, c, col in [(axes[0], "norm", C_NORM), (axes[1], "sqli", C_SQLI)]:
    for split, ls in [("random", "-"), ("group", "--")]:
        s = np.load(RESULTS / f"e5_nn_sim_{split}_{c}.npy")
        ax.hist(s, bins=bins, histtype="step", lw=2, color=col, ls=ls, density=True,
                label=f"{split} split (median {np.median(s):.2f})")
    ax.set_title(f"{c}: max cosine sim. of each test row to train rows (same class)")
    ax.set_xlabel("char 3-gram TF-IDF cosine similarity")
    ax.legend(loc="upper left")
axes[0].set_ylabel("Density")
fig.tight_layout()
savefig(fig, "e5_nn_similarity")

conds = ["rule ')'"] + CONDS
cols = ["#999999", C_NORM, C_SQLI, C_THIRD, "#6a4ce2"]
w = 0.16
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.15, 1]})
# 左: 分布内 (random / group / original) の誤り率
schemes = [("random_stratified", "random split\n(5 seeds)"), ("group_StratifiedGroupKFold", "group split\n(5 seeds)"),
           ("original_train->test", "original\ntrain->test")]
ax = axes[0]
for j, (cond, col) in enumerate(zip(conds, cols)):
    sub = [summary[(summary.scheme == s) & (summary.condition == cond)] for s, _ in schemes]
    vals = [100 * (1 - r.acc_mean.values[0]) for r in sub]
    errs = [100 * (r.acc_std.values[0] if r.n_runs.values[0] > 1 else 0) for r in sub]
    ax.bar(np.arange(len(schemes)) + (j - 2) * w, vals, width=w - 0.02, color=col, label=cond, yerr=errs,
           error_kw={"elinewidth": 1, "capsize": 2, "ecolor": "#666666"})
ax.set_xticks(np.arange(len(schemes)), [s for _, s in schemes], fontsize=9)
ax.set_ylabel("Error rate [%] (1 - accuracy)")
ax.set_title("In-distribution: error rate by split (bars: mean, whiskers: SD)")
ax.grid(axis="x", visible=False)
ax.legend(fontsize=8, loc="upper left")
# 右: 分布外 (lexical) の Recall と FPR
ax = axes[1]
lexr = summary[summary.scheme == "lexical_OOD(train=original train)"].set_index("condition").loc[conds]
x = np.arange(len(conds))
ax.bar(x - 0.18, 100 * lexr.recall, width=0.34, color=C_SQLI, label="Recall (SQL statements detected)")
ax.bar(x + 0.18, 100 * lexr.fpr_mean, width=0.34, color=C_NORM, label="FPR (benign text flagged)")
for i, (r, f) in enumerate(zip(lexr.recall, lexr.fpr_mean)):
    ax.text(i - 0.18, 100 * r + 1.5, f"{100*r:.0f}", ha="center", fontsize=8)
    ax.text(i + 0.18, 100 * f + 1.5, f"{100*f:.0f}", ha="center", fontsize=8)
ax.set_xticks(x, conds, fontsize=9)
ax.set_ylim(0, 110)
ax.set_ylabel("%")
ax.set_title("Out-of-distribution: payload_test_lexical.csv (train = payload_train)")
ax.grid(axis="x", visible=False)
ax.legend(fontsize=8, loc="upper right")
fig.suptitle("E5: generalization under different splits (hyperparameters fixed to E4 best)", y=1.02)
fig.tight_layout()
savefig(fig, "e5_split_comparison")
