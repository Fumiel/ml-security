"""全実験の JSON を集約し、比較表 (CSV/Markdown) を作る。新しい実験は行わない。"""
import json

import pandas as pd

from common import RESULTS


def J(name):
    return json.loads((RESULTS / name).read_text())


r1, r2, r3, r4 = J("r1_eda.json"), J("r2_dt.json"), J("r3_lgbm.json"), J("r4_ensemble.json")
r4b = J("r4b_xgb_book_params.json")
e1, e2, e3, e4 = J("e1_optuna_direction.json"), J("e2_tfidf_leak.json"), J("e3_rule_baseline.json"), J("e4_controlled.json")

# ------------------------------------------------------------ 再現: 掲載値 (公式ノートブックの保存出力) vs 実測
def cm(m):
    return f"[[{m['tn']}, {m['fp']}], [{m['fn']}, {m['tp']}]]"


rep = [
    ("(2) 正常の平均エントロピー (train)", f"{r1['entropy_train']['book_notebook_values']['norm_mean']:.6f}", f"{r1['entropy_train']['norm']['mean']:.6f}"),
    ("(2) SQLiの平均エントロピー (train)", f"{r1['entropy_train']['book_notebook_values']['sqli_mean']:.6f}", f"{r1['entropy_train']['sqli']['mean']:.6f}"),
    ("(3) SQLiの閉じ括弧割合 (train)", "90.91%", f"{r1['close_paren_train']['sqli']:.2%}"),
    ("(3) 正常の閉じ括弧割合 (train)", "0.01%", f"{r1['close_paren_train']['norm']:.2%}"),
    ("(4) 決定木 best_params (Chapter7)", str(r2["R4a_chapter7"]["book_notebook"]["best_params"]), str(r2["R4a_chapter7"]["best_params"])),
    ("(4) 決定木 正解率 (Chapter7)", "96.71751%", f"{100*r2['R4a_chapter7']['test']['accuracy']:.5f}%"),
    ("(4) 決定木 混同行列 (Chapter7)", str(r2["R4a_chapter7"]["book_notebook"]["cm"]), cm(r2["R4a_chapter7"]["test"])),
    ("(4') 決定木 best_params (練習問題版)", str(r2["R4b_practice"]["book_notebook"]["best_params"]), str(r2["R4b_practice"]["best_params"])),
    ("(4') 決定木 正解率 (練習問題版)", "98.29244%", f"{100*r2['R4b_practice']['test']['accuracy']:.5f}%"),
    ("(4') 決定木 混同行列 (練習問題版)", str(r2["R4b_practice"]["book_notebook"]["cm"]), cm(r2["R4b_practice"]["test"])),
    ("(5) TF-IDF 特徴数", "43", str(r3["n_features"])),
    ("(5) LightGBMTunerCV 'Best score' (=1-logloss)", "0.9990562", f"{r3['tuner']['book_style_best_score_1_minus_logloss']:.7f}"),
    ("(5) LightGBM 正解率", "99.96684%", f"{100*r3['test']['accuracy']:.5f}%"),
    ("(5) LightGBM 混同行列", "[[3847, 0], [2, 2183]]", cm(r3["test"])),
    ("(6) 練習 LightGBM 正解率", "99.96684%", f"{100*r4['lgbm']['test']['accuracy']:.5f}%"),
    ("(6) 練習 XGBoost 正解率 (公式コードの表示値)", "99.96684%", f"{100*r4['xgb']['test_as_in_book_code(np.rint(preds)=LightGBM)']['accuracy']:.5f}%"),
    ("(6) 練習 XGBoost 目的関数値の種類数 (30試行)", "1 (全試行 0.000331565)",
     f"{len(r4['xgb']['objective_unique_values'])} (全試行 {r4['xgb']['objective_unique_values'][0]:.6g})"),
    ("(6) 練習 アンサンブル 正解率", "99.96684%", f"{100*r4['ensemble']['accuracy_official_formula']:.5f}%"),
    ("(6) 練習 アンサンブル 混同行列", "[[3847, 0], [2, 2183]]", cm(r4["ensemble"]["test"])),
]
rep = pd.DataFrame(rep, columns=["item", "book_notebook_value", "measured"])
rep["match"] = rep.book_notebook_value == rep.measured
rep.to_csv(RESULTS / "summary_reproduction.csv", index=False)

# ------------------------------------------------------------ 公式分割テスト (6,032行) 上の全モデル比較
rows = []


def add(exp, name, m, note=""):
    rows.append({"experiment": exp, "model": name, "accuracy": m["accuracy"], "precision": m["precision"], "recall": m["recall"],
                 "f1": m["f1"], "fpr": m["fpr"], "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"], "note": note})


add("R4a", "書籍 決定木 (Chapter7, minimize)", r2["R4a_chapter7"]["test"], "book condition")
add("R4b", "書籍 決定木 (練習, neg_log_loss minimize)", r2["R4b_practice"]["test"], "book condition")
add("R5", "書籍 TF-IDF+LightGBM", r3["test"], "book condition (TF-IDF fit on all data)")
add("R6", "練習 LightGBM", r4["lgbm"]["test"], "book condition")
add("R6", "練習 XGBoost 自身の予測 (診断)", r4["xgb"]["test_xgb_own_predictions(diagnostic)"], "book's code evaluates LightGBM instead")
add("R6", "練習 XGBoost 書籍出力のbest_params・自身の予測 (診断)", r4b["test_xgb_own"], "book notebook's trial-0 params, own predictions")
add("R6", "練習 アンサンブル", r4["ensemble"]["test"], "book condition")
e3_test = [r for r in e3["rule_close_paren"] if r["eval_set"].startswith("official_split_test")][0]
add("E3", "ルール: ')' を含めばSQLi", e3_test, "no learning")
for r in e4["results"]:
    if r["condition"].startswith("rule"):
        continue
    add("E4", r["condition"], {k[5:]: v for k, v in r.items() if k.startswith("test_")}, f"tuned {e4['n_trials_per_condition']} trials, maximize CV acc")
tbl = pd.DataFrame(rows)
tbl.to_csv(RESULTS / "summary_official_test.csv", index=False)

with open(RESULTS / "summary.md", "w") as f:
    f.write("# 結果サマリ (自動生成: src/summarize.py)\n\n## 再現: 公式ノートブック保存出力 vs 実測\n\n")
    f.write(rep.to_markdown(index=False))
    f.write("\n\n## 公式分割テストデータ (6,032行) 上の比較\n\n")
    t = tbl.copy()
    for c in ["accuracy", "precision", "recall", "f1"]:
        t[c] = t[c].map(lambda v: f"{v:.5f}")
    t["fpr"] = t["fpr"].map(lambda v: f"{v:.5f}")
    f.write(t.to_markdown(index=False))
    f.write("\n")
print(rep.to_string())
print(tbl.round(5).to_string())
print("[saved] results/summary_reproduction.csv, summary_official_test.csv, summary.md")
