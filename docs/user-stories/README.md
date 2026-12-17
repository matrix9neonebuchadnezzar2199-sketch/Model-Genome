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

Phase 13 サプライチェーン: `DNA-027`（`tests/test_supply_chain.py`）、`DNA-028`/`DNA-029`（`tests/test_supply_chain_ui.py`）、Node `tests/js/supply_chain_harness.js`。