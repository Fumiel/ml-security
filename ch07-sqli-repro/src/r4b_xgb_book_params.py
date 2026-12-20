"""Phase 1 (6) 補足診断: 公式ノートブックの出力に残っている XGBoost の best_params (= 試行0 の乱数パラメータ)
で XGBRegressor を学習し、XGBoost 自身の予測で評価する。書籍の実行で XGBoost 単体が実際にどの程度だったかの推定。
(ライブラリ版が異なるため厳密な再現ではない。テストデータはパラメータ選択に使っていない。)
"""
import numpy as np
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer

from common import env_info, load_official_concat, metrics, official_split, save_json

BOOK_XGB_PARAMS = {"eta": 0.23485225158730041, "gamma": 0.21919050231670764, "max_depth": 14, "min_child_weight": 0.01515942380470655,
                   "max_delta_step": 0.386802781670313, "subsample": 0.1703023157408503, "reg_lambda": 550.4010320502056,
                   "reg_alpha": 158.9000644201991}
df = load_official_concat()
y = df["label"].values
X = TfidfVectorizer(ngram_range=(1, 1), analyzer="char", min_df=0.1).fit_transform(df["payload"])
tr, te = official_split(len(df))
p = xgb.XGBRegressor(**BOOK_XGB_PARAMS).fit(X[tr], y[tr]).predict(X[te])
m = metrics(y[te], np.clip(np.rint(p), 0, 1))
out = {"env": env_info(), "book_xgb_params": BOOK_XGB_PARAMS, "test_xgb_own": m, "pred_range": [float(p.min()), float(p.max())]}
print(out["test_xgb_own"], out["pred_range"])
save_json(out, "r4b_xgb_book_params.json")
