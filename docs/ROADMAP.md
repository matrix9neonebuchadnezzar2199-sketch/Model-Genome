# Model-Genome ロードマップ（v1.4.0）

## 現状（2026-12-17）

| 項目 | 状態 |
|---|---|
| 版番号正本 | `pyproject.toml` → **1.4.0**（ローカル実装・検証済み。**未コミット**） |
| 公開リリース | **未**（タグ出荷・PyPI・配布宣言なし） |
| ライセンス | **MIT**（`LICENSE`・`pyproject.toml` `license = "MIT"`、2026-12-17 採用・反映済み） |
| Phase 13 / `1.3.0` | `supply_chain` 9 行・GitHub Actions `ci.yml` **成功済み**（当該リビジョンのリモート CI） |
| v1.4.0 追加 | Phase 14〜17 のコード・単体テストは **ローカル実装・検証済み**。**未コミット・リモート CI 未実施** |

v1.4.0 は **1 つの統合増分**。Phase 14〜17 は別版としての「既出荷」ではない。

---

## ブリーフ

1. **目的**: 検査範囲の明示（14）・合成ベンチ（15）・比較／Theta サンプリング透明性（16）・配布メタ（17）。UI は既存 7 ビューに追記のみ。
2. **構成**: `model_genome/`、`web/`、`scripts/`（`benchmark_lib/`・`benchmark.py`・`evaluate_theta.py`・`release_manifest.py`・`build_exe.py`）、`data/benchmark/`、`docs/`。
3. **境界**: 推論・pickle 実行・Jinja `compile`/`render`・live IoC 解決なし。
4. **完了（出荷前の人間判断）**: 下記検証コマンド緑、実機大モデル目視、`docs/RELEASE.md` の手順で manifest 検証、マスター明示の G7。
5. **検証**: 各 Phase §04。ベンチ件数・精度の正本は **`docs/benchmark/report.md`**（本書・Phase 15 は件数を固定しない）。
6. **優先順位**: 非実行 > 範囲の正直な開示 > 再現性 > 速度。

---

## Phase 14〜17（v1.4.0）

| WS | 文書 | 実装の要 |
|---:|---|---|
| 14 | [PHASE-14-reliability.md](./PHASE-14-reliability.md) | `inspection_scope`、`guard/jinja_scan.py`（regex＋`Environment.parse` AST） |
| 15 | [PHASE-15-benchmark.md](./PHASE-15-benchmark.md) | `scripts/benchmark.py`・`data/benchmark/` |
| 16 | [PHASE-16-comparison.md](./PHASE-16-comparison.md) | `weight_comparison`・`ThetaPanel.sampling`・`evaluate_theta.py` |
| 17 | [PHASE-17-distribution.md](./PHASE-17-distribution.md) | MIT・`SECURITY.md`・`release_manifest.py`・`docs/RELEASE.md` |

依存の目安: 13 → 14 → 15（ラベル整合）／16（partial 語彙）／17（マニフェスト列挙）。

---

## 検証コマンド（リポジトリルート）

```text
python -m pip install -e ".[dev]"
python -m ruff check model_genome tests scripts
python -m pytest -q
python TEST.py
node --check web/i18n.js web/schematic.js web/app.js
node tests/js/poll_job_harness.js
node tests/js/supply_chain_harness.js
node tests/js/scope_harness.js
python scripts/run-user-story-tests.py
python scripts/benchmark.py --manifest data/benchmark/manifest.json --report docs/benchmark/run.json --markdown docs/benchmark/report.md
```

`ci.yml` は上記のうち ruff・pytest・TEST.py・node harness（supply_chain まで）を実行。**benchmark CLI と `release-integrity.yml` は push では自動実行しない**。

All_Status 正本: `docs/user-stories/summary.md`（Phase 13 時点 **29/29 pass**）。

---

## 外部独立検証（**明示的に延期**）

本統合の完了条件に **含めない**。着手はマスター承認後。

| ID | 内容 | プロトコル要点 |
|---|---|---|
| **IV-1** | 同意済み所持モデルでの再現 | 層化採取・倫理確認・生 IoC の公開禁止 |
| **IV-2** | 合成ベンチ外ラベル | ラベル固定 → ブラインド実行 → `scripts/benchmark.py` と同メトリクスで別レポート。詳細は [data/benchmark/README.md](../data/benchmark/README.md) |
| **IV-3** | 第三者再現ビルド | `requirements-release.lock` 一致・`release_manifest.py verify` |
| **IV-4** | CI attestation 運用 | `release-integrity.yml` の `workflow_dispatch`＋`attest: true` の手動試験 |

IV-2 の synthetic 結果（開発用）は **`docs/benchmark/report.md` のみ**を数値正本とする。それは本番精度の証明ではない。

---

## 残リスク（横断）

- 単一指標・ベンチ満点を「安全」と誤読しない（UI・HTML に免責あり）。
- `inspection_scope` の `partial` と検出 `flagged` の混同。
- Theta `sampling` と `evaluate_theta` 精度の混同（別契約）。

---

## 参照

- [00-index.md](./00-index.md) · [02-data-contracts.md](./02-data-contracts.md) · [PHASE-13-supply-chain.md](./PHASE-13-supply-chain.md) · [RELEASE.md](./RELEASE.md)