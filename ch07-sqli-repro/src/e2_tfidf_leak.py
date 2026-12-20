"""E2: TF-IDF の fit 範囲によるデータリークの影響。

条件
  A_official : TfidfVectorizer を分割前の全30,156行で fit_transform (公式コード)。CV も同じ行列を fold 分割。
  B_fixed    : 分割後、訓練データのみで fit。CV では Pipeline により各 fold の訓練部分のみで fit。
統一する条件: 公式の分割 (random_state=101)、CV=StratifiedKFold(5, shuffle, rs=42)、分類器と探索空間・予算・seed。

Part 1: LightGBM のハイパーパラメータを固定 (LGBMClassifier 既定値, n_estimators=100) し、リークの純粋な影響を見る。
Part 2: 両条件で同じ予算 (models.N_TRIALS) の Optuna 探索 (CV 正解率 maximize) を行い、テストで1回評価する。
診断: 語彙 (min_df=0.1 で選ばれる文字) と IDF 値が全データ fit と訓練のみ fit でどれだけ異なるか。
"""
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import cross_validate

from common import RESULTS, env_info, load_official_concat, metrics, official_split, save_json
from models import N_TRIALS, SUGGEST, VEC_OPTS, cv_splitter, make_clf, make_pipeline, tune

df = load_official_concat()
text, y = df["payload"].values, df["label"].values
tr, te = official_split(len(df))
out = {"env": env_info(), "vectorizer": VEC_OPTS, "n_trials": N_TRIALS, "split_seed": 101}

# ---------------------------------------------------------------- 診断: 語彙と IDF の差
v_all = TfidfVectorizer(**VEC_OPTS).fit(text)
v_tr = TfidfVectorizer(**VEC_OPTS).fit(text[tr])
voc_all, voc_tr = set(v_all.vocabulary_), set(v_tr.vocabulary_)
common_terms = sorted(voc_all & voc_tr)
idf_diff = np.array([v_all.idf_[v_all.vocabulary_[t]] - v_tr.idf_[v_tr.vocabulary_[t]] for t in common_terms])
fold_vocab_diffs = []
for k, (a, b) in enumerate(cv_splitter().split(text[tr], y[tr])):
    vf = set(TfidfVectorizer(**VEC_OPTS).fit(text[tr][a]).vocabulary_)
    fold_vocab_diffs.append({"fold": k, "only_in_fold": sorted(vf - voc_all), "missing_in_fold": sorted(voc_all - vf)})
# min_df 境界付近 (文書頻度 8%-12%) の文字: 語彙がデータ範囲に左右されうる候補
dfreq = pd.Series({c: np.mean([c in s for s in text]) for c in sorted(set("".join(text)))})
dfreq_tr = pd.Series({c: np.mean([c in s for s in text[tr]]) for c in dfreq.index})
near = pd.DataFrame({"df_all": dfreq, "df_train": dfreq_tr})
near = near[(near.df_all > 0.08) & (near.df_all < 0.12)].sort_values("df_all")
X_all_A = v_all.transform(text)
X_te_B = v_tr.transform(text[te])
out["diagnostics"] = {
    "n_vocab_all": len(voc_all), "n_vocab_train": len(voc_tr),
    "only_in_all": sorted(voc_all - voc_tr), "only_in_train": sorted(voc_tr - voc_all),
    "idf_abs_diff_max": float(np.abs(idf_diff).max()), "idf_abs_diff_mean": float(np.abs(idf_diff).mean()),
    "test_matrix_abs_diff_max": float(abs(X_all_A[te] - X_te_B).max()) if voc_all == voc_tr else None,
    "cv_fold_vocab_diffs_vs_all": fold_vocab_diffs,
    "chars_near_min_df_threshold": near.round(4).reset_index(names="char").to_dict(orient="records"),
}
print(out["diagnostics"]["n_vocab_all"], out["diagnostics"]["n_vocab_train"], out["diagnostics"]["idf_abs_diff_max"])


def run_condition(cond, params):
    """固定パラメータで CV と test を評価。"""
    if cond == "A_official":
        clf = make_clf("lgbm", params)
        cv = cross_validate(clf, X_all_A[tr], y[tr], cv=cv_splitter(), scoring=["accuracy", "neg_log_loss"], n_jobs=5)
        pred = make_clf("lgbm", params).fit(X_all_A[tr], y[tr]).predict(X_all_A[te])
    else:
        pipe = make_pipeline("tfidf", "lgbm", params)
        cv = cross_validate(pipe, text[tr], y[tr], cv=cv_splitter(), scoring=["accuracy", "neg_log_loss"], n_jobs=5)
        pred = make_pipeline("tfidf", "lgbm", params).fit(text[tr], y[tr]).predict(text[te])
    return {"cv_accuracy_mean": float(cv["test_accuracy"].mean()), "cv_accuracy_std": float(cv["test_accuracy"].std()),
            "cv_logloss_mean": float(-cv["test_neg_log_loss"].mean()), **{f"test_{k}": v for k, v in metrics(y[te], pred).items()}}


rows = []
# ---------------------------------------------------------------- Part 1: 固定パラメータ
for cond in ["A_official", "B_fixed"]:
    r = run_condition(cond, {})
    rows.append({"part": "fixed_params(LGBM default)", "condition": cond, "params": "{}", **r})
    print(rows[-1])

# ---------------------------------------------------------------- Part 2: 同一予算の探索
for cond in ["A_official", "B_fixed"]:
    t0 = time.time()
    if cond == "A_official":
        from sklearn.model_selection import cross_val_score

        study = tune(lambda t: cross_val_score(make_clf("lgbm", SUGGEST["lgbm"](t)), X_all_A[tr], y[tr], cv=cv_splitter(),
                                               scoring="accuracy", n_jobs=5).mean())
    else:
        from models import tune_pipeline

        study = tune_pipeline("tfidf", "lgbm", text[tr], y[tr])
    r = run_condition(cond, study.best_params)
    rows.append({"part": f"tuned(n_trials={N_TRIALS})", "condition": cond, "params": str(study.best_params),
                 "tune_sec": time.time() - t0, "best_cv_in_search": study.best_value, **r})
    print(rows[-1])

res = pd.DataFrame(rows)
res.to_csv(RESULTS / "e2_tfidf_leak.csv", index=False)
out["results"] = res.to_dict(orient="records")
save_json(out, "e2_tfidf_leak.json")
