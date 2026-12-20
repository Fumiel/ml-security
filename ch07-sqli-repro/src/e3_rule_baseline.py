"""E3: 閉じ括弧の有無のみによるルールベース分類器。

rule(payload) = 1 (SQLi) if ')' in payload else 0
学習するパラメータを持たないため、評価データだけを変えて適用する:
  - 公式の分割のテスト側 (random_state=101; Phase 1 と同じ 6,032 行)
  - 公式の分割の訓練側 (5-fold の各検証 fold; CV 値として ML と並べるため)
  - 元データセットの分割 payload_test.csv (norm+sqli)
  - payload_test_lexical.csv (norm=自然文 1,000件 vs sql-syntax=SQL文 87件; 分布外データ)
加えて、書籍の決定木 (criterion=entropy, max_depth=1) の予測がこのルールと一致するかを確認する。
補足 (参考): 長さの閾値のみのルール (閾値は訓練側で正解率最大となる値を選択)。
"""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from common import (MANUAL_FEATURES, RESULTS, SEED, env_info, load_official_concat, metrics, official_split, plot_confusion,
                    read_raw, save_json, savefig, setup_mpl)
from models import cv_splitter


def rule(payloads):
    return np.array([1 if ")" in s else 0 for s in payloads])


df = load_official_concat()
text, y = df["payload"].values, df["label"].values
tr, te = official_split(len(df))
out = {"env": env_info()}
rows = []

# 公式分割のテスト側
m_test = metrics(y[te], rule(text[te]))
rows.append({"eval_set": "official_split_test(rs=101)", **m_test})
# 訓練側の CV fold
fold_m = [metrics(y[tr][b], rule(text[tr][b])) for _, b in cv_splitter().split(text[tr], y[tr])]
rows.append({"eval_set": "official_split_train_cv5(mean)", **{k: float(np.mean([f[k] for f in fold_m])) for k in fold_m[0]}})
# 全データ
rows.append({"eval_set": "all_norm+sqli(30,156)", **metrics(y, rule(text))})
# 元の payload_test.csv
ot = df[df.orig_split == "test"]
rows.append({"eval_set": "original_payload_test.csv", **metrics(ot.label, rule(ot.payload))})
# lexical (分布外)
lex = read_raw("payload_test_lexical")
lex = lex[lex.attack_type.isin(["norm", "sql-syntax"])]
y_lex = (lex.attack_type == "sql-syntax").astype(int).values
rows.append({"eval_set": "payload_test_lexical(norm vs sql-syntax)", **metrics(y_lex, rule(lex.payload))})
res = pd.DataFrame(rows)
res.to_csv(RESULTS / "e3_rule_baseline.csv", index=False)
print(res.to_string())
out["rule_close_paren"] = res.to_dict(orient="records")
out["lexical_fp_examples"] = lex[(y_lex == 0) & (rule(lex.payload) == 1)].payload.head(8).tolist()
out["lexical_sql_without_paren_examples"] = lex[(y_lex == 1) & (rule(lex.payload) == 0)].payload.str[:120].head(5).tolist()
out["sqli_without_paren_examples_test"] = list(pd.Series(text[te])[(y[te] == 1) & (rule(text[te]) == 0)].head(10))

# SQL の記号を含まない (英数字と先頭の '-' のみの) SQLi ラベル行: 文字列だけでは正常値と区別できない
alnum = df[(df.attack_type == "sqli") & df.payload.str.fullmatch(r"-?[a-z0-9]+")]
out["sqli_alnum_only"] = {"n_all": int(len(alnum)), "examples": alnum.payload.head(15).tolist(),
                          "n_in_official_test": int(np.isin(alnum.index.values, te).sum()),
                          "identical_string_in_norm": int(alnum.payload.isin(set(df[df.attack_type == "norm"].payload)).sum())}
print(out["sqli_alnum_only"])

# 書籍の決定木 (depth=1) との一致
X = df[MANUAL_FEATURES]
dt = DecisionTreeClassifier(criterion="entropy", max_depth=1, random_state=SEED).fit(X.iloc[tr], y[tr])
p_dt = dt.predict(X.iloc[te])
out["book_dt_depth1_vs_rule"] = {
    "root_feature": MANUAL_FEATURES[dt.tree_.feature[0]], "root_threshold": float(dt.tree_.threshold[0]),
    "n_test_disagreements": int((p_dt != rule(text[te])).sum()),
    "n_all_disagreements": int((dt.predict(X) != rule(text)).sum()),
}
print(out["book_dt_depth1_vs_rule"])

# 参考: 長さ閾値ルール
L = np.array([len(s) for s in text])
ths = np.arange(1, 300)
acc_tr = [np.mean((L[tr] > t).astype(int) == y[tr]) for t in ths]
t_best = int(ths[int(np.argmax(acc_tr))])
out["supplementary_length_threshold_rule"] = {
    "threshold(len > t => sqli), chosen on train": t_best, "train_accuracy": float(max(acc_tr)),
    "official_split_test": metrics(y[te], (L[te] > t_best).astype(int)),
    "payload_test_lexical": metrics(y_lex, (lex.payload.str.len().values > t_best).astype(int)),
}
print(out["supplementary_length_threshold_rule"])
save_json(out, "e3_rule_baseline.json")

plt = setup_mpl()
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
for ax, (t, mm) in zip(axes, [("Rule ')' : official test split", m_test),
                              ("Rule ')' : original payload_test.csv", rows[3]),
                              ("Rule ')' : payload_test_lexical", rows[4])]):
    plot_confusion(ax, [[mm["tn"], mm["fp"]], [mm["fn"], mm["tp"]]], f"{t}\nacc={mm['accuracy']:.4%}  FPR={mm['fpr']:.3%}")
fig.tight_layout()
savefig(fig, "e3_rule_confusion")
