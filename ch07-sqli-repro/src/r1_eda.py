"""Phase 1 (1)-(3): データセット調査、エントロピー、閉じ括弧の出現割合の再現。

公式条件: エントロピーと閉じ括弧の割合は payload_train.csv のみで計算 (Chapter7.ipynb セル3-13)。
補足として train+test 結合 (分類実験で使う 30,156 行) でも計算する。
"""
import numpy as np
import pandas as pd

from common import (C_NORM, C_SQLI, RESULTS, H_entropy, env_info, read_raw, save_json, savefig, setup_mpl)

plt = setup_mpl()
out = {"env": env_info()}

# ------------------------------------------------------------ (1) dataset survey
files = ["payload_full", "payload_train", "payload_test", "payload_test_lexical"]
survey, length_rows = {}, []
for f in files:
    d = read_raw(f)
    real_len = d.payload.astype(str).str.len()
    mism = d[d.length != real_len]
    survey[f] = {
        "rows": int(len(d)),
        "columns": list(d.columns),
        "label_counts": d.label.value_counts().to_dict(),
        "attack_type_counts": d.attack_type.value_counts().to_dict(),
        "missing_per_column": d.isna().sum().to_dict(),
        "empty_payload": int((d.payload.astype(str).str.len() == 0).sum()),
        "length_column_mismatch": int(len(mism)),
        "length_mismatch_examples": [
            {"payload": p, "length_col": int(l), "len_str": int(len(p))}
            for p, l in zip(mism.payload.head(5), mism.length.head(5))
        ],
        "exact_duplicate_payload_rows": int(d.payload.duplicated().sum()),
    }
    for at, g in d.groupby("attack_type"):
        s = g.payload.str.len()
        length_rows.append({"file": f, "attack_type": at, "n": len(g), "mean": s.mean(), "std": s.std(),
                            "min": s.min(), "q25": s.quantile(.25), "median": s.median(),
                            "q75": s.quantile(.75), "max": s.max()})
out["survey"] = survey
length_df = pd.DataFrame(length_rows)
length_df.to_csv(RESULTS / "r1_length_stats.csv", index=False)
print(length_df.round(1).to_string())

# README の記載値との照合
full = read_raw("payload_full")
out["readme_check"] = {
    "readme_claims": {"norm": 19304, "anom": 11763, "sqli": 10852, "xss": 532, "cmdi": 89, "path-traversal": 290,
                      "total_text": "over 3100 values (誤記: 実際は 31,067)"},
    "measured": {**full.label.value_counts().to_dict(), **full.attack_type.value_counts().to_dict(), "total": len(full)},
}

# ------------------------------------------------------------ (2) entropy (公式: payload_train のみ)
df = read_raw("payload_train")
norm_e = np.array([H_entropy(i) for i in df[df.attack_type == "norm"].payload])
sqli_e = np.array([H_entropy(i) for i in df[df.attack_type == "sqli"].payload])


def desc(a):
    return {"n": int(len(a)), "mean": float(a.mean()), "std": float(a.std(ddof=1)), "min": float(a.min()),
            "q25": float(np.quantile(a, .25)), "median": float(np.median(a)), "q75": float(np.quantile(a, .75)),
            "max": float(a.max())}


out["entropy_train"] = {"norm": desc(norm_e), "sqli": desc(sqli_e),
                        "book_notebook_values": {"norm_mean": 2.7658075808985836, "sqli_mean": 4.289379819336267}}
# 補足: train+test 結合
both = pd.concat([read_raw("payload_train"), read_raw("payload_test")])
out["entropy_train_plus_test"] = {
    k: desc(np.array([H_entropy(i) for i in both[both.attack_type == k].payload])) for k in ["norm", "sqli"]}

# 公式と同じ形式 (bins=30, range=(0,6)) のヒストグラムを1枚に並べる
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=False)
for ax, a, c, t in [(axes[0], norm_e, C_NORM, "norm (payload_train)"), (axes[1], sqli_e, C_SQLI, "sqli (payload_train)")]:
    ax.hist(a, bins=30, range=(0, 6), color=c, edgecolor="white", linewidth=0.6)
    ax.axvline(a.mean(), color="#191919", lw=1, ls="--")
    ax.text(a.mean() + 0.05, ax.get_ylim()[1] * 0.92, f"mean={a.mean():.3f}", fontsize=9)
    ax.set_title(f"Entropy: {t}, n={len(a):,}")
    ax.set_xlabel("Shannon entropy [bit]")
    ax.set_ylabel("Count")
fig.tight_layout()
savefig(fig, "r1_entropy_hist")

# 重ね合わせ (密度) 版
fig, ax = plt.subplots(figsize=(6, 3.4))
bins = np.linspace(0, 6, 31)
ax.hist(norm_e, bins=bins, density=True, histtype="step", lw=2, color=C_NORM, label=f"norm (n={len(norm_e):,})")
ax.hist(sqli_e, bins=bins, density=True, histtype="step", lw=2, color=C_SQLI, label=f"sqli (n={len(sqli_e):,})")
ax.set_xlabel("Shannon entropy [bit]")
ax.set_ylabel("Density")
ax.set_title("Entropy distribution (payload_train.csv)")
ax.legend()
fig.tight_layout()
savefig(fig, "r1_entropy_overlay")

# 長さ分布 (補足: 長さとエントロピーの相関を示す)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
dn, ds = df[df.attack_type == "norm"], df[df.attack_type == "sqli"]
axes[0].hist([dn.payload.str.len(), ds.payload.str.len()], bins=np.arange(0, 400, 10), color=[C_NORM, C_SQLI],
             label=["norm", "sqli"], histtype="step", lw=2, density=True)
axes[0].set_xlabel("Payload length [chars]")
axes[0].set_ylabel("Density")
axes[0].set_title("Length distribution (payload_train.csv)")
axes[0].legend()
axes[1].scatter(dn.payload.str.len(), norm_e, s=8, alpha=.35, color=C_NORM, label="norm", linewidths=0)
axes[1].scatter(ds.payload.str.len(), sqli_e, s=8, alpha=.35, color=C_SQLI, label="sqli", linewidths=0)
axes[1].set_xscale("log")
axes[1].set_xlabel("Payload length [chars, log]")
axes[1].set_ylabel("Entropy [bit]")
axes[1].set_title("Length vs entropy")
axes[1].legend(markerscale=2)
fig.tight_layout()
savefig(fig, "r1_length_entropy")
out["corr_length_entropy_train"] = float(np.corrcoef(np.log(df[df.attack_type.isin(['norm', 'sqli'])].payload.str.len()),
                                                     [H_entropy(i) for i in df[df.attack_type.isin(['norm', 'sqli'])].payload])[0, 1])

# ------------------------------------------------------------ (3) closing parenthesis
def paren_rate(d):
    return float(d.payload.str.contains(r"\)").sum() / len(d))  # 公式は str.contains('\)') (正規表現)


rows = []
for name, d in [("payload_train", df), ("train+test", both), ("payload_full", full)]:
    for at, g in d.groupby("attack_type"):
        rows.append({"data": name, "attack_type": at, "n": len(g), "n_with_close_paren": int(g.payload.str.contains(r"\)").sum()),
                     "rate": paren_rate(g)})
paren_df = pd.DataFrame(rows)
paren_df.to_csv(RESULTS / "r1_close_paren_rates.csv", index=False)
print(paren_df.to_string())
out["close_paren_train"] = {"sqli": paren_rate(df[df.attack_type == "sqli"]), "norm": paren_rate(df[df.attack_type == "norm"]),
                            "book_notebook_values": {"sqli": "90.91%", "norm": "0.01%"}}
out["norm_payloads_with_close_paren_train_plus_test"] = both[(both.attack_type == "norm") & both.payload.str.contains(r"\)")].payload.tolist()

fig, ax = plt.subplots(figsize=(5.5, 3))
sub = paren_df[paren_df.data == "train+test"].set_index("attack_type").loc[["norm", "sqli", "xss", "cmdi", "path-traversal"]]
colors = [C_NORM, C_SQLI, "#999999", "#999999", "#999999"]
bars = ax.barh(sub.index[::-1], sub.rate[::-1] * 100, color=colors[::-1], height=0.6)
for b, r, n in zip(bars, sub.rate[::-1], sub.n_with_close_paren[::-1]):
    ax.text(b.get_width() + 1, b.get_y() + b.get_height() / 2, f"{r:.2%} ({n:,})", va="center", fontsize=9)
ax.set_xlim(0, 115)
ax.set_xlabel("Rows containing ')' [%]")
ax.set_title("Share of payloads containing ')' (payload_train + payload_test)")
ax.grid(axis="y", visible=False)
fig.tight_layout()
savefig(fig, "r1_close_paren_rate")

save_json(out, "r1_eda.json")
print({k: out[k] for k in ["entropy_train", "close_paren_train"]})
