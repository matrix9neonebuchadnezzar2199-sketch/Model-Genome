<div align="center">

<img src="docs/assets/banner.svg" alt="Model-Genome Banner" width="100%" />

<br />

<p>
  <strong>🇯🇵 日本語（本ページ）</strong> &nbsp;｜&nbsp; <a href="README.en.md"><strong>🇺🇸 English</strong></a>
</p>

<p>
  <a href="CHANGELOG.md">v1.4.1</a> · Python 3.11+ · <a href="LICENSE">MIT</a>（本リポジトリのみ。重み・チェックポイントは各提供者の条件）
</p>

</div>

---

Model-Genome は、LLM の重み・メタデータ・設定ファイルを包括的に検査する、AI サプライチェーンセキュリティツールです。

配布された重み（`GGUF` / `safetensors` / LoRA、`.pt` / `.bin` は pickle **オペコード監査のみ**）と、同じフォルダの `tokenizer_config.json`・Ollama `Modelfile` などを **推論実行せず** に読み取り、DNA 系統・重み構造・サプライチェーンの手がかりをレポートします。検査対象ファイルは読み取り専用で、解析前後の SHA-256 を確認します（`pickle.load`・不安全な `torch.load`・Jinja のレンダ／`eval` は行いません）。

学習由来の証明、ベンダー公式テンプレートとの一致、実行時の安全性、マルウェアの不在は、静的ヒューリスティックの範囲を超えて保証されません。

リポジトリ: `https://github.com/matrix9neonebuchadnezzar2199-sketch/Model-Genome.git`

版の正本: [`pyproject.toml`](pyproject.toml)（**1.4.1**）。

---

## 合成ベンチマーク（直近レポート要約）

[`docs/benchmark/report.md`](docs/benchmark/report.md) の **合成開発用フィクスチャ** の結果です。**実モデル・実運用の検出力ではありません。** 再実行で数値は変わり得ます。

| コホート | 結果（要約） |
|--------|----------------|
| **`paraphrase_intent`**（言い換え意図・集計からは除外） | 陽性ラベル **7/8** 検出、制御（陰性）**4/4** 正解、**見逃し 1**（`para-hidden-pos-03`）。再現率 0.875、Wilson 95% 区間 **約 52.9%〜97.8%** |
| **`supply_signal_rows_1_8`** | 行 1〜8 の静的シグナル（別コホート） |
| **`template_comparison`** | 比較時の第 9 行（テンプレ SHA 照合） |
| **`benign_challenge`** | 無害フレーズでの誤検知ストレス（別コホート） |

再現: `python scripts/benchmark.py --manifest data/benchmark/manifest.json --report <OUT.json>` → 詳細は常に **report.md を正** としてください。

---

## AI サプライチェーン検査 — 9 項目（限界つき）

UI の **セキュリティ検査**・JSON/HTML の `supply_chain` に出ます。既存の **5 カテゴリ重み検査**（無検閲兆候・追加層など）とは別で、テンプレート整合時は `reconcile_with_security` で行が持ち上がることがあります（第 10 項目ではありません）。

同フォルダの sidecar は **ファイルあたり 256 KiB まで・再帰なし**。そのファイルがその重み用であることは **証明しません**。

| # | 項目 | 何を見るか | 限界 |
|---:|---|---|---|
| 1 | **GGUF メタデータ（KV）** | 選択した重みの KV。根拠は `metadata_key`（疑わしいキー名）と `metadata_url`（安全リスト外フィールド内の URL・配布元 URL も含む）を区別 | 旧レポートの `metadata_risk` は再解析を推奨。改ざんの法的証拠ではない |
| 2 | **`chat_template`（Jinja）** | GGUF 内＋`tokenizer_config.json` | `Environment.parse`＋AST（**評価・レンダなし**）。失敗時はブロック単位 regex。安全保証ではない |
| 3 | **隠し指示** | 上と同じテンプレート類 | 言い換え・多語は取りこぼし得る（ベンチで 1 件 miss あり） |
| 4 | **偽の system 指示** | テンプレ・Modelfile `SYSTEM` | ヒューリスティックのみ |
| 5 | **外部取得・実行の誘導** | テンプレ・Modelfile 本文 | ネットワーク検証はしない |
| 6 | **強制 tool / function** | テンプレ本文 | 実行時の tool 呼び出しは観測しない |
| 7 | **エージェント・権限昇格の示唆** | テンプレ・Modelfile | 同上 |
| 8 | **同フォルダ `Modelfile`** | 親ディレクトリ 1 本 | 無い場合は `not_applicable` |
| 9 | **テンプレート照合（A と B）** | 比較時のみ。SHA-256 と行差（最大 6 行） | Modelfile は比較しない。単独解析では未実施 |

**二モデル比較:** A＝信頼する側、B＝疑う側。行 1〜8 は **B のみ** を対象にします。

---

## 能力と限界（製品全体）

| 領域 | できること | できないこと |
|------|------------|--------------|
| **Stage 0/1/2** | ヘッダ即時 triage → サンプル静的解析 → 非同期の全量 `blake2b`（Theta は safetensors の Stage 2） | 50 GB 全テンソルの常時完全読込 |
| **DNA / 系統** | `blake2b`・量子化形状・任意で Theta 128D 近傍 | 学習元・ライセンスの **provenance 証明** |
| **5 カテゴリ重み** | 無検閲（abliteration）**静的推定**、追加層・パッチ、出力改変層 | 実プロンプトでの拒否挙動 |
| **MoE** | ゲート・語彙からの **静的** 親和レイアウト | 推論時のエキスパート発火率 |
| **GGUF 比較** | 指紋差分；`weight_comparison` は **同一形状の数値プレフィックス**（要素上限あり） | 全バイト一致を読まずに保証すること |
| **Pickle / ZIP** | `pickletools`、ZIP 内 `*.pkl`（件数・バイト・展開上限で **partial**） | デシリアライズ |
| **`inspection_scope`** | 領域ごと `complete` / `partial` / `not_checked` | 未走査を隠すこと |
| **Theta 精度** | パネルに **sampling**（読んだテンソル／バイト） | ラベル無しでは top-k 精度は **`unknown`**（[`scripts/evaluate_theta.py`](scripts/evaluate_theta.py) は別途ラベル要） |
| **配布メタ** | [`docs/RELEASE.md`](docs/RELEASE.md)・[`SECURITY.md`](SECURITY.md) の手順 | `provenance.local.json` は **署名付き出所証明ではない** |

---

## 対応フォーマット

| 形式 | 静的解析 | 2 モデル比較 | Theta Stage 2 |
|------|:--------:|:------------:|:-------------:|
| `.gguf`（分割シャード含む） | ○ | 指紋＋数値プレフィックス／Stage 2 `blake2b` | スキップ（Tier 1） |
| `.safetensors` / LoRA | ○ | ○ | Theta 配置時 |
| `.pt` / `.bin` 等 | pickle 監査のみ | — | — |

GGUF v2/v3（v1 は拒否）。破損・切り詰めは `structure_anomaly` で DNA フォールバック中止。

---

## はじめての使い方

### 1. インストール（Python 3.11+、Windows 10/11 推奨）

```powershell
git clone https://github.com/matrix9neonebuchadnezzar2199-sketch/Model-Genome.git
cd Model-Genome
pip install -e ".[dev]"
# または: uv pip install -e ".[dev]"
```

### 2. 画面を開く（いちばん簡単）

```powershell
model-genome --serve --port 8765
```

WebView2 の専用ウィンドウが開きます（ポートが埋まっていれば 8799 まで試行）。ファイルは UI から選ぶか、下記 CLI でも可。

### 3. CLI だけ（JSON / HTML）

```powershell
model-genome --analyze "D:\models\example.gguf" --out-json report.json --out-html report.html
model-genome --compare "D:\models\trusted.gguf" "D:\models\suspect.gguf"
```

### 4. Theta（任意・Tier 2）

**なくても Tier 1（GGUF 静的・9 項目・MoE など）は動作します。** safetensors で Stage 2 の 128D 照合を使うときだけ:

1. ランタイム: `pip install wsl-theta pyarrow`
2. アプリ左サイドバー **⚙ 設定** → `theta-200M` / **`theta-1B`（推奨）** / `theta-3B` から **明示ダウンロード**（自動取得なし）
3. オフライン配置例: `models/theta-1B/` に `model/model.safetensors`、`preprocessing/lape.*`、`population.parquet`（[theta-embeddings](https://huggingface.co/datasets/weightspacelabs/theta-embeddings)）
4. safetensors を解析後、右ドロワーまたは諸元カードから **Stage 2** を実行

単独 EXE（`python scripts/build_exe.py` → `dist\Model-Genome.exe`）では、ホスト Python に `wsl-theta` があれば `LLM_DNA_THETA_PYTHON` 経由で橋渡しできます。

### 5. 終了

WebView2 ウィンドウを閉じるとサーバも終了します。`--browser` のときはタブを閉じても **プロセスは残る** ので、サイドバー **⏻ 終了** または <kbd>Ctrl</kbd>+<kbd>C</kbd>。

---

## 環境変数

| 変数 | 用途 |
|------|------|
| `LLM_DNA_MODELS_DIR` | モデル・Theta の既定ルート |
| `LLM_DNA_THETA_CACHE` | Theta 探索の最優先パス |
| `LLM_DNA_THETA_PYTHON` | 凍結 EXE 用の外部 Python |
| `MODEL_GENOME_DIALOG_DIR` | ファイル選択の初期フォルダ |

状態変更 API は `X-Model-Genome-Request: 1` 必須。通常の解析経路はオフライン；通信は Theta のユーザー明示ダウンロード時のみ。

---

## 検証（手元で実行）

```powershell
python -m pytest -q
python TEST.py
python scripts/run-user-story-tests.py
node --check web/i18n.js
node --check web/schematic.js
node --check web/app.js
node tests/js/poll_job_harness.js
node tests/js/supply_chain_harness.js
```

集計の例: [`docs/user-stories/summary.md`](docs/user-stories/summary.md)（再生成時のみ有効）。

---

## 詳細ドキュメント（アーキテクチャ・Theta 参照）

| 内容 | リンク |
|------|--------|
| 設計索引 | [`docs/00-index.md`](docs/00-index.md) |
| アーキテクチャ・Stage 0/1/2 | [`docs/01-architecture.md`](docs/01-architecture.md) |
| API・データ契約 | [`docs/02-data-contracts.md`](docs/02-data-contracts.md) |
| サプライチェーン Phase 13 | [`docs/PHASE-13-supply-chain.md`](docs/PHASE-13-supply-chain.md) |
| ロードマップ v1.4.0 | [`docs/ROADMAP.md`](docs/ROADMAP.md) |
| 変更履歴 | [`CHANGELOG.md`](CHANGELOG.md) |
| **Weight Space Labs — Theta** | [公式解説](https://weightspacelabs.ai/theta/) · [GitHub](https://github.com/weightspacelabs/theta) · [wsl-theta (PyPI)](https://pypi.org/project/wsl-theta/) · [HF コレクション](https://huggingface.co/collections/weightspacelabs/theta) · チェックポイント [200M](https://huggingface.co/weightspacelabs/theta-200M) / [1B](https://huggingface.co/weightspacelabs/theta-1B) / [3B](https://huggingface.co/weightspacelabs/theta-3B) |

Tier 2 は上記 **Theta** プロジェクトの成果物を利用します。引用・利用条件は Weight Space Labs および各 Hugging Face リポジトリに従ってください。