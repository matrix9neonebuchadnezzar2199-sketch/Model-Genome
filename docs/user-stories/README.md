# Model-Genome user stories

| ファイル | 用途 |
|----------|------|
| `user-stories-matrix.csv` | マトリクス（生成物） |
| `test-results.csv` | 直近テスト結果 |
| `summary.md` | 集計 |

正本: `scripts/user_story_catalog.py`（列 `test_refs` は `;` 区切りの pytest ノード）

```powershell
cd H:\CURSOR\Model-Genome
# カタログだけ再生成（検証なし）
python scripts/run-user-story-tests.py --matrix-only
# 全ストーリー（TEST.py + test_refs の pytest）
python scripts/run-user-story-tests.py
```

**版**: v1.4.0（`DNA-004` は `/api/version` と一致）。

| Phase | ストーリー | pytest / Node |
|-------|-----------|---------------|
| 13 サプライチェーン | DNA-027〜029 | `test_supply_chain.py`, `test_supply_chain_ui.py`, `supply_chain_harness.js` |
| 14 信頼性 | DNA-030〜032 | `test_inspection_scope.py`, `test_template_ast.py`, `test_scope_ui.py`, `scope_harness.js` |
| 15 ベンチ | DNA-033 | `test_benchmark.py` |
| 16 比較・Theta | DNA-034〜035 | `test_weight_comparison.py`, `test_evaluate_theta.py` |
| 17 配布 | DNA-036 | `test_release_manifest.py` |

CI は Node ハーネス（poll / supply chain / scope）のあと `run-user-story-tests.py` でマトリクスと `summary.md` を更新する。