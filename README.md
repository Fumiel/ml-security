# ml-security (櫻井研究室 輪講)

『セキュリティエンジニアのための機械学習』(オライリー・ジャパン) の輪講用リポジトリ。

| パス | 内容 |
|---|---|
| `ch07-sqli-repro/` | 第7章「SQLインジェクションの検出」の再現実験と追加検証 (E1〜E6)。詳細は [ch07-sqli-repro/README.md](ch07-sqli-repro/README.md) |
| `ml-security-jp/` | 書籍公式リポジトリ (submodule, [oreilly-japan/ml-security-jp](https://github.com/oreilly-japan/ml-security-jp) @ `565def08`) |
| `HttpParamsDataset/` | データセット (submodule, [Morzeux/HttpParamsDataset](https://github.com/Morzeux/HttpParamsDataset) @ `926670a7`) |

公式コードとデータセットは変更せず、submodule として実験時のコミットに固定している。

```bash
git clone --recurse-submodules <this-repo-url>
cd ml-security/ch07-sqli-repro
uv sync
./run_all.sh
```
