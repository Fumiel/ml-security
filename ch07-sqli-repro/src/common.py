"""第7章 再現・追加実験で共通に使うユーティリティ。

公式ノートブック (ml-security-jp/ch07/Chapter7.ipynb) の前処理を関数化したもの。
元データ (../HttpParamsDataset) は読み込むだけで変更しない。
"""
from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT.parent / "HttpParamsDataset"
BOOK_REPO = ROOT.parent / "ml-security-jp"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

# 公式コードの分割条件 (Chapter7.ipynb セル19/26)
OFFICIAL_SPLIT_SEED = 101
OFFICIAL_TEST_SIZE = 0.2
# 本実験で追加した乱数seed (公式コードでは未指定の箇所)
SEED = 0
CV_SEED = 42  # 練習問題ノートブックの StratifiedKFold(random_state=42) に合わせる

MANUAL_FEATURES = ["length", "entropy", "closing_parenthesis"]

# 図の配色 (dataviz skill の reference palette, light mode)
C_NORM = "#257de0"   # categorical slot 1 (blue)  : 正常
C_SQLI = "#f47230"   # categorical slot 2 (orange): SQLi
C_THIRD = "#00b894"  # categorical slot 3 (aqua)
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"


# ---------------------------------------------------------------- features
def H_entropy(x: str) -> float:
    """公式コードと同一のシャノンエントロピー (bit)。"""
    prob = [float(x.count(c)) / len(x) for c in dict.fromkeys(list(x))]
    H = -sum([p * np.log2(p) for p in prob])
    return H


def func_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    """公式コード func_preprocessing と同じ処理 (norm/sqli 抽出, entropy, 閉じ括弧, label 0/1)。"""
    train_rows = (df.attack_type == "norm") | (df.attack_type == "sqli")
    df = df[train_rows]
    entropies, closing_parenthesis = [], []
    for i in df["payload"]:
        entropies.append(H_entropy(i))
        closing_parenthesis.append(1 if i.count(")") else 0)
    df = df.assign(entropy=entropies)
    df = df.assign(closing_parenthesis=closing_parenthesis)
    rep = df.label.map({"norm": 0, "anom": 1}).astype(int)  # 公式は .replace (pandas>=2.2 で FutureWarning のため map に置換; 結果は同一)
    df = df.assign(label=rep)
    return df


def read_raw(name: str) -> pd.DataFrame:
    """元CSVを読み込む (name: payload_train / payload_test / payload_full / payload_test_lexical)。"""
    return pd.read_csv(DATA_DIR / f"{name}.csv")


def load_official_concat() -> pd.DataFrame:
    """公式コードと同様に train/test を前処理して縦結合 (30,156行)。

    行順は公式の X_all と同一。元の分割を示す列 `orig_split` を追加する。
    """
    tr = func_preprocessing(read_raw("payload_train")).assign(orig_split="train")
    te = func_preprocessing(read_raw("payload_test")).assign(orig_split="test")
    df = pd.concat([tr, te])
    df = df.reset_index(drop=False).rename(columns={"index": "orig_index"})
    return df


def official_split(n: int, seed: int = OFFICIAL_SPLIT_SEED):
    """公式の train_test_split(test_size=0.2, shuffle=True, random_state=101) と同じ行インデックスを返す。

    train_test_split の並べ替えは配列の中身に依存しないため、行番号を分割すれば
    X_all / TF-IDF行列を直接分割した場合と同じ行集合になる。
    """
    from sklearn.model_selection import train_test_split

    idx = np.arange(n)
    tr, te = train_test_split(idx, test_size=OFFICIAL_TEST_SIZE, shuffle=True, random_state=seed)
    return tr, te


_HEX = re.compile(r"0x[0-9a-f]+")
_DIG = re.compile(r"\d+")
_QUOTED4 = re.compile(r"(['\"])[a-z]{4}\1")
_ALIAS4 = re.compile(r"\bas [a-z]{4}\b")
_PAREN_ALIAS4 = re.compile(r"\)[a-z]{4}\)")
_REPEAT_LIST = re.compile(r"([^,()]+)(?:,\1)+")        # "0,0,0" / "null,null" / "sysusers as sys0,..." の繰り返し
_REPEAT_CONCAT = re.compile(r"((?:chr|char)\(0\)(?:\|\||\+))+")  # chr(0)||chr(0)||... の連結


def template(s: str) -> str:
    """類似payloadをまとめるための簡易正規化 (E5)。

    sqlmap が生成する乱数 (数値・16進・4文字のランダム文字列/別名) と、列数だけが異なる
    繰り返し (union all select 0,0,0 等) を同一視する。
    正常データでは数字列のみが置換される。ヒューリスティックであり完全ではない。
    """
    s = s.lower()
    s = _HEX.sub("0x#", s)
    s = _DIG.sub("0", s)
    s = _QUOTED4.sub(r"\1R\1", s)
    s = _ALIAS4.sub("as R", s)
    s = _PAREN_ALIAS4.sub(")R)", s)
    s = _REPEAT_CONCAT.sub("CHR*", s)
    s = _REPEAT_LIST.sub(r"\1,*", s)
    return s


# ---------------------------------------------------------------- metrics
def metrics(y_true, y_pred) -> dict:
    """正解率・Precision・Recall・F1・誤検知率(FPR)・混同行列 (正例=SQLi=1)。"""
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

    y_true = np.asarray(y_true).ravel().astype(int)
    y_pred = np.asarray(y_pred).ravel().astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "errors": int(fp + fn),
    }


# ---------------------------------------------------------------- io
def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def save_json(obj, name: str) -> Path:
    p = RESULTS / name
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_default))
    print(f"[saved] {p.relative_to(ROOT)}")
    return p


def git_sha(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def env_info() -> dict:
    import lightgbm, matplotlib, optuna, sklearn, xgboost

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__, "xgboost": xgboost.__version__, "optuna": optuna.__version__,
        "matplotlib": matplotlib.__version__,
        "ml-security-jp_sha": git_sha(BOOK_REPO),
        "HttpParamsDataset_sha": git_sha(DATA_DIR),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


# ---------------------------------------------------------------- figures
def setup_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "svg.fonttype": "none",
    })
    return plt


def savefig(fig, name: str):
    for ext in ("png", "svg"):
        p = FIGURES / f"{name}.{ext}"
        fig.savefig(p)
    print(f"[saved] figures/{name}.png/.svg")
    import matplotlib.pyplot as plt

    plt.close(fig)


def plot_confusion(ax, cm, title: str):
    """混同行列 (行=正解, 列=予測)。セル値は件数。"""
    cm = np.asarray(cm)
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    ax.imshow(np.log1p(cm), cmap=cmap, vmin=0, vmax=np.log1p(cm.max()))
    ax.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        dark = np.log1p(v) > 0.6 * np.log1p(cm.max())
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=11, color="white" if dark else TEXT)
    ax.set_xticks([0, 1], ["norm", "sqli"])
    ax.set_yticks([0, 1], ["norm", "sqli"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)


_CORE_PRE = re.compile(r"""^-?0?%?['"]?\)*(?: as r)?(?: where 0=0)?[;\s]*""")
_CORE_SUF = re.compile(r"""(?:\s*(?:and|or)\s*\(*\s*['"%]*r?['"%]*\s*(?:=|like)\s*['"%]*r?['"%]*)?\s*(?:--|#|/\*.*|;)?\s*$""")


def core(s: str) -> str:
    """template() からさらに sqlmap の境界文字列 (先頭の 1')) 等, 末尾のコメント/釣り合わせ句) を除いた「攻撃の中核」。"""
    t = _CORE_PRE.sub("", template(s))
    t = _CORE_SUF.sub("", t)
    return t.strip() or "<empty>"


def group_key(payload: str, attack_type: str) -> str:
    """E5 のグループ分割キー。

    sqli: core() (境界文字列と乱数を除いた攻撃の中核。例: 'union all select 0,*')
    norm: 数字を1文字ずつ '0' に置換した小文字列 (書式が同じ値をまとめる。例: 郵便番号 '00000')
    """
    if attack_type == "sqli":
        return "sqli:" + core(payload)
    return "norm:" + _DIG1.sub("0", payload.lower())


_DIG1 = re.compile(r"\d")
