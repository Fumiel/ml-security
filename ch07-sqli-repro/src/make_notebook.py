"""結果確認用ノートブック notebooks/ch07_results.ipynb を生成する (実験は再実行せず results/ と figures/ を読むだけ)。"""
import nbformat as nbf

from common import ROOT

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# 第7章 SQLインジェクション検出: 再現実験と追加実験の結果\n\n"
       "このノートブックは `results/` と `figures/` に保存済みの結果を読み込んで表示するだけです。"
       "実験の再実行は `./run_all.sh` で行います。考察は `reports/` を参照してください。"),
    code("import json, pandas as pd\nfrom pathlib import Path\nfrom IPython.display import Image, display, Markdown\n"
         "R, F = Path('../results'), Path('../figures')\nJ = lambda n: json.loads((R / n).read_text())\n"
         "pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 80)\n"
         "print(json.dumps(J('r1_eda.json')['env'], indent=1, ensure_ascii=False))"),
    md("## Phase 1: 再現 (公式ノートブックの保存出力との比較)"),
    code("pd.read_csv(R / 'summary_reproduction.csv')"),
    md("### (1) データセット"),
    code("s = J('r1_eda.json')['survey']\npd.DataFrame({k: {'rows': v['rows'], **{f'attack:{a}': c for a, c in v['attack_type_counts'].items()},"
         " 'missing': sum(v['missing_per_column'].values()), 'length列不一致': v['length_column_mismatch'], '重複行': v['exact_duplicate_payload_rows']}"
         " for k, v in s.items()}).fillna(0).astype(int)"),
    code("pd.read_csv(R / 'r1_length_stats.csv').round(1)"),
    md("### (2) エントロピー / (3) 閉じ括弧"),
    code("display(Image(F / 'r1_entropy_hist.png', width=800)); display(Image(F / 'r1_length_entropy.png', width=800))"),
    code("display(pd.read_csv(R / 'r1_close_paren_rates.csv')); display(Image(F / 'r1_close_paren_rate.png', width=550))"),
    md("### (4) 決定木 / (5) TF-IDF + LightGBM / (6) アンサンブル"),
    code("for f in ['r2_dt_confusion', 'r3_lgbm_confusion', 'r4_ensemble_confusion']:\n    display(Image(F / f'{f}.png', width=900))"),
    code("r4 = J('r4_ensemble.json')\nprint('XGB 目的関数値の種類:', r4['xgb']['objective_unique_values'])\n"
         "print('XGB 自身の予測での正解率:', r4['xgb']['test_xgb_own_predictions(diagnostic)']['accuracy'], 'pred range', r4['xgb']['xgb_pred_range'])"),
    md("## Phase 2"),
    md("### E1: Optuna の最適化方向"),
    code("display(pd.DataFrame(J('e1_optuna_direction.json')['summary'])); display(Image(F / 'e1_landscape.png', width=900))"),
    md("### E2: TF-IDF のデータリーク"),
    code("e2 = J('e2_tfidf_leak.json')\nprint({k: e2['diagnostics'][k] for k in ['n_vocab_all','n_vocab_train','only_in_all','only_in_train','idf_abs_diff_max']})\n"
         "pd.read_csv(R / 'e2_tfidf_leak.csv')[['part','condition','cv_accuracy_mean','cv_logloss_mean','test_accuracy','test_fp','test_fn']]"),
    md("### E3: ルールベース (閉じ括弧のみ)"),
    code("display(pd.read_csv(R / 'e3_rule_baseline.csv').round(5)); print(J('e3_rule_baseline.json')['book_dt_depth1_vs_rule'])\n"
         "display(Image(F / 'e3_rule_confusion.png', width=900))"),
    md("### E4: 特徴量 × 分類器"),
    code("display(pd.read_csv(R / 'e4_controlled.csv')[['condition','cv_accuracy_mean','test_accuracy','test_precision','test_recall','test_f1','test_fpr','test_fp','test_fn']].round(5))\n"
         "display(pd.DataFrame(J('e4_controlled.json')['split_seed_robustness']).round(5))\n"
         "display(Image(F / 'e4_errors.png', width=700)); display(Image(F / 'e4_confusion.png', width=1000))"),
    md("### E5: データセットの偏りと汎化"),
    code("e5 = J('e5_dataset_bias.json')\nprint(json.dumps(e5['exact_duplicates'], indent=1)[:1500])\n"
         "display(pd.DataFrame({k: v['share_test_rows_key_seen_in_train(official_random_split)'] for k, v in e5['normalized_keys'].items()}))\n"
         "display(pd.read_csv(R / 'e5_nn_similarity.csv').round(3))"),
    code("display(pd.read_csv(R / 'e5_split_summary.csv').round(5))\ndisplay(Image(F / 'e5_nn_similarity.png', width=900)); display(Image(F / 'e5_split_comparison.png', width=1000))"),
    md("### E6: 特徴量重要度とアブレーション"),
    code("display(pd.read_csv(R / 'e6_ablation.csv')[['model','ablation','n_features','accuracy','recall','fpr','fp','fn']].round(5))\n"
         "display(Image(F / 'e6_importance.png', width=1000)); display(Image(F / 'e6_ablation.png', width=700))"),
    md("## 公式分割テストデータ上の全モデル比較"),
    code("pd.read_csv(R / 'summary_official_test.csv').round(5)"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
p = ROOT / "notebooks" / "ch07_results.ipynb"
nbf.write(nb, p)
print(f"[saved] {p.relative_to(ROOT)}")
