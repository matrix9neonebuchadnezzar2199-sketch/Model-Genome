<div align="center">

<img src="docs/assets/banner.svg" alt="Model-Genome Banner" width="100%" />

<br />

<!-- Language Switcher -->
<p>
  <strong>🇯🇵 日本語 (Current)</strong> &nbsp;｜&nbsp; <a href="README.en.md"><strong>🇺🇸 English</strong></a>
</p>

<!-- Badges Row 1: Version & Core Stack -->
<p>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Version-v1.3.0-00d4ff?style=for-the-badge&labelColor=0f172a" alt="Version v1.3.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?style=for-the-badge&logo=python&logoColor=white&labelColor=0f172a" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-WebView2%20EXE-009688?style=for-the-badge&logo=fastapi&logoColor=white&labelColor=0f172a" alt="FastAPI & WebView2 EXE" />
  <img src="https://img.shields.io/badge/Execution-Zero--Execution%20Static-34d399?style=for-the-badge&labelColor=0f172a" alt="Zero-Execution Static" />
</p>

<!-- Badges Row 2: Engine & QA -->
<p>
  <img src="https://img.shields.io/badge/Engine-Tier%201%20Static%20%2B%20Tier%202%20Theta%20128D-8b5cf6?style=for-the-badge&labelColor=0f172a" alt="Tier 1 + Tier 2 Theta 128D" />
  <img src="https://img.shields.io/badge/Pipeline-Stage%200%2B1%20%2F%20Stage%202%20Async-fbbf24?style=for-the-badge&labelColor=0f172a" alt="Stage 0+1 / Stage 2" />
  <img src="https://img.shields.io/badge/QA-pytest%20%7C%20PROBE%20%7C%20CI-34d399?style=for-the-badge&labelColor=0f172a" alt="QA: pytest, PROBE, CI" />
</p>

<p>
  <a href="#overview">概要</a> &nbsp;·&nbsp;
  <a href="#what-is-theta">Theta とは</a> &nbsp;·&nbsp;
  <a href="#origin-story">開発の経緯（Theta の壁と突破）</a> &nbsp;·&nbsp;
  <a href="#architecture">ツールの仕組み</a> &nbsp;·&nbsp;
  <a href="#usage">使い方</a> &nbsp;·&nbsp;
  <a href="#api-and-config">API・設定</a> &nbsp;·&nbsp;
  <a href="#theta-references">本家リンク・参考文献</a>
</p>

</div>

---

> [!IMPORTANT]
> **絶対原則 — 完全非実行（Zero-Execution）＆原本不変（SHA-256 Immutable）**
> `Model-Genome` は検査対象の配布 LLM 重みに対して **`pickle.load` / `torch.load(weights_only=False)` / モデル推論（`forward`） / `eval` / Jinja テンプレート評価実行を一切行いません**。読み取り専用 `mmap` と `GuardedHandle` により、解析前後でファイル SHA-256・サイズ・タイムスタンプが不変であることを毎回検証します。また、分析用 Theta モデルの自動ダウンロードは行いません（すべてユーザー明示操作・fail-closed 設計）。

---

<a id="toc"></a>
## 📑 目次

<details open>
<summary><strong>セクション一覧（クリックで開閉）</strong></summary>

| # | セクション | 主な内容 |
|---:|---|---|
| 1 | [概要](#overview) | 解決する課題・対応フォーマット・コア機能 |
| 2 | [Weight Space Labs「Theta」とは？](#what-is-theta) | 重み空間基盤モデル Theta の概要と 3 バリアント仕様 |
| 3 | [開発の経緯 — なぜ Theta 単体では LLM 分析に使えないのか](#origin-story) | 発端の仮説、実運用で直面した **5 つの技術的障壁**、ハイブリッド設計による突破 |
| 4 | [ツールの仕組み（アーキテクチャ）](#architecture) | Mermaid 構成図・Stage 0/1/2・非実行ガード・Theta 実用化設計・3 ペイン 7 ビュー UI |
| 5 | [使い方（Quickstart & Usage）](#usage) | Python 起動・単独 WebView2 EXE・CLI・Theta 導入手順・安全な終了方法 |
| 6 | [環境変数・REST API リファレンス](#api-and-config) | 環境変数と全 25 エンドポイント仕様 |
| 7 | [検証・品質保証（QA）](#verification) | `pytest` / `TEST.py`（PROBE）/ All_Status（DNA-001〜029）/ CI 同等の `node --check`・2 ハーネス |
| 8 | [プロジェクト構成 & ドキュメント索引](#repo-layout) | ディレクトリツリー・設計書・開発日記への導線 |
| 9 | [本家 Theta リンク・参考文献・謝辞](#theta-references) | Weight Space Labs 公式リンク・モデル・データセット・関連論文・BibTeX |
| 10 | [制約・セキュリティポリシー・バージョン管理](#policy) | 静的推定の限界・運用制約・バージョン正本 |

</details>

---

<a id="overview"></a>
## 1. 概要

**LLM の重み・メタデータ・設定ファイルを包括的に検査する、AI サプライチェーンセキュリティツール** — **Model-Genome** は、ローカルに配布された LLM 重み（`GGUF` / `safetensors` / `LoRA`、および `.pt`・`.bin` の pickle 静的監査）と、同ディレクトリの `tokenizer_config.json`・Ollama `Modelfile` 等を **一度も推論実行せず** にフォレンジック検査し、**「出自・系統（DNA）」「重み・構造セキュリティ（5 カテゴリ）」「サプライチェーン監査（9 項目）」「MoE エキスパート構成」「2 モデル間差分」** を根拠付きで可視化するデスクトップ／CLI 解析ツールです。

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>🧬 DNA 系統鑑定 &amp; Theta 128D 近傍</h3>
      <ul>
        <li><strong>Tier 1（静的）</strong>: <code>blake2b</code> テンソルハッシュ照合＋量子化構造幾何＋分割シャード自動統合による近縁モデル Top-5 ％鑑定</li>
        <li><strong>Tier 2（Gate C2 / Stage 2）</strong>: Weight Space Labs <strong>Theta</strong> による 128 次元重み空間エンコード＆ 5 万モデル母集団（<code>population.parquet</code>）近傍照合</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>🛡 5 カテゴリ重み検査 ＋ 9 項目サプライチェーン</h3>
      <ul>
        <li><strong>5 カテゴリ（重み・構造）</strong>: 単一の「危険度％」に丸めず、<strong>無検閲（Abliteration）・追加層・追加パッチ・出力改変層・非実行ガード</strong> を独立評価</li>
        <li><strong>9 項目（設定・テンプレート）</strong>: メタデータ・チャットテンプレート・同梱 <code>Modelfile</code> を静的に見る（詳細は <a href="#supply-chain-nine">下記</a>）。結果は <code>supply_chain</code> 各行に <code>evidence</code> 付き</li>
        <li>同フォルダの <code>tokenizer_config.json</code> / <code>Modelfile</code> は 1 ファイル <strong>256 KiB 上限</strong>・再帰なし。読めない場合は <code>not_scanned</code> / <code>partial</code></li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>⚡ 50 GB 級モデルを低メモリで段階解析</h3>
      <ul>
        <li><strong>Stage 0+1（同期）</strong>: <code>&lt; 0.2s</code> トリアージ → RAM 約 200 MB 目安・1〜3 秒で即時可視化</li>
        <li><strong>Stage 2（非同期）</strong>: 4 MiB ストリーミング全量 <code>blake2b</code>・Theta 128D 実照合（リアルタイム進捗・途中キャンセル・HTTP 409 同時実行ガード）</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>🖥 ネイティブ単独 EXE &amp; 3 ペイン SF Cyber UI</h3>
      <ul>
        <li>PyInstaller + <strong>Edge WebView2</strong> による約 34 MB の単独 <code>Model-Genome.exe</code>（外部ブラウザ不要・ウィンドウ閉鎖で自動終了・実行中確認＆永続ログ完備）</li>
        <li>概要トップ <strong>2D SVG SF 構成図</strong>（5 ブロック・MoE 二重六角形・エキスパート構成ドーナツ）・<strong>JP/EN 切替</strong>・Dark/Light 最適化・7 ビュー＋右ドロワー 3 タブ＋⚙ Theta 設定・指紋登録・HTML/JSON 出力・履歴 50 件</li>
      </ul>
    </td>
  </tr>
</table>

### 対応フォーマットと検査範囲

| フォーマット | Tier 1 静的検査 | 2 モデル比較 | Tier 2（Theta 128D） | 備考 |
|---|:---:|:---:|:---:|---|
| **`.gguf`**（単体・分割シャード） | ✅ フル対応 | ✅ Stage 1 / 2 | ⏭️ `skipped`（Tier 1 使用） | 全シャードを 1 モデルとして統合（テンソル数・量子化構成・`blake2b`・セキュリティ検査・プローブ）。第 2 シャード単体指定時も第 1 シャードから語彙・arch を補完し、欠損シャードがあれば Stage 2 は `partial`。型表に無い最新・将来の量子化型もオフセット構造からブロック長を自律推論して解析を継続（切り詰め・改ざんは構造異常で停止） |
| **`.safetensors`**（本体・LoRA・Draft） | ✅ フル対応 | ✅ Stage 1 / 2 | ✅ **Stage 2 対応** | ヘッダ境界・重複オフセット・EOF 超過検証、<code>dflash2</code> 草案識別 |
| **`.pt` / `.bin` / `.pth` / `.ckpt`** | 🛡 Pickle 静的監査 | — | — | `pickletools` による静的監査のみ（デシリアライズ厳禁）。`GLOBAL` / `INST` / `STACK_GLOBAL` / `EXT*` を PyTorch・NumPy 標準型の許可リストで照合し、`STOP` 後の連結 pickle・protocol 0/1・ZIP 内 `*.pkl` まで走査 |
| **破損 `.gguf.part`** | 🚨 異常検知 | — | — | `structure_anomaly` 判定時に DNA 誤フォールバックを自動中止 |

<a id="supply-chain-nine"></a>
### AI サプライチェーン検査 — 9 項目の見方

**どこに出るか**: 左サイドバーのサマリと、中央 **4. セキュリティ検査** 内の **AI サプライチェーン検査** 表（`supply_chain`・5 カテゴリ重み検査の上）。単独解析・2 モデル比較の JSON / HTML 出力にも同じリストが載ります。

**同フォルダ読取の注意**: 重みと同じディレクトリにある `tokenizer_config.json` や `Modelfile` を読むだけです。**そのファイルが本当にその重み用かは証明しません**（別モデル用の設定が置いてあるだけの可能性があります）。信頼できる組み合わせを検証するときは、**重みごとにフォルダを分ける**運用を推奨します。

| # | 項目 | 単独解析で見る対象 | 2 モデル比較（A＝信頼する側、B＝疑う側） |
|---:|---|---|---|
| 1 | GGUF メタデータ（KV） | 選択した重み | **B** の重み・メタ |
| 2 | `chat_template` の危険な Jinja 構文（正規表現のみ・実行しない） | GGUF 内テンプレ＋同フォルダ `tokenizer_config.json` | **B** 側のみ |
| 3 | 以前の指示を無視させる隠し文言 | 同上 | **B** 側のみ |
| 4 | 偽のシステム指示 | テンプレ・`Modelfile` の `SYSTEM` 等 | **B** 側のみ |
| 5 | 外部ファイルの取得・実行を促す指示 | テンプレ・`Modelfile` 本文 | **B** 側のみ |
| 6 | 強制 tool / function 呼び出しを促す記述 | テンプレ本文 | **B** 側のみ |
| 7 | エージェント操作・権限昇格を示唆する文言 | テンプレ・`Modelfile` | **B** 側のみ |
| 8 | 同フォルダの Ollama `Modelfile` | **B** の親ディレクトリ | **B** の親ディレクトリ |
| 9 | テンプレート照合（A 対 B） | 比較時のみ（第 9 行は未照合） | テンプレートごとに SHA-256 を照合し、内容が異なる場合は差のある行番号を最大6件表示します。Modelfile は比較対象外です。 |

公式ベンダーテンプレートとの自動照合は行いません。ヒューリスティックの手がかりであり、安全性や無検閲の保証ではありません。

---

<a id="what-is-theta"></a>
## 2. Weight Space Labs「Theta」とは？

[**Theta**](https://weightspacelabs.ai/theta/) は **Weight Space Labs** によって公開された **「ニューラルネットワークの基盤モデル（A Foundation Model of Neural Networks）」** です。

従来の AI モデルがテキスト・画像・コードを学習対象とするのに対し、Theta は **ニューラルネットワークの重みパラメータそのもの** を学習対象とします。Hugging Face 上の 320 万以上のモデルから精選された **50,000 個のオープンウェイトモデル** で訓練された条件付き変分オートエンコーダ（Conditional VAE / 最大 3B パラメータの Transformer）であり、以下の特性を持ちます。

- **重み空間の 128 次元圧縮（128D Latent Space）**: モデルのテンソル群をコンパクトな 128 次元潜在ベクトルへ符号化し、重み空間上での類似度比較・系統クラスタリング・再構成・潜在最適化を実現します。
- **LAPE（Layer-level context）と Description 条件付け**: 各層の名前と形状から生成する層埋め込み（LAPE）とテキスト記述によって、多様なアーキテクチャのテンソルを文脈付きで処理します。
- **5 万モデルの潜在母集団（`theta-embeddings`）**: 50,000 モデルの 128D 潜在座標を収めた `population.parquet` により、未知モデルが重み空間上のどのドメイン・系統に近接するかを照合できます。

### Theta 公式チェックポイント（`Model-Genome` 設定画面から選択導入可能）

| バリアント | パラメータ規模 | ディスク目安 | 特徴・Model-Genome での位置づけ | 公式 Hugging Face |
|---|---:|---:|---|---|
| **`theta-200M`** | 200M | ~2.6 GB | 最小 RAM/GPU で Tier 2 近傍照合を試す軽量版 | [`weightspacelabs/theta-200M`](https://huggingface.co/weightspacelabs/theta-200M) |
| **`theta-1B`** ⭐ | 1B | ~5.5 GB | **推奨既定**。精度と計算コストのバランスに優れた Gate C2 標準バックボーン | [`weightspacelabs/theta-1B`](https://huggingface.co/weightspacelabs/theta-1B) |
| **`theta-3B`** | 3B | ~14.9 GB | 最高品質の重み空間エンコード（大容量ディスク・高性能環境向け） | [`weightspacelabs/theta-3B`](https://huggingface.co/weightspacelabs/theta-3B) |
| **Embeddings DB** | 50k models | バリアント別 | 128D 近傍検索に使う母集団テーブル（`population.parquet`） | [`weightspacelabs/theta-embeddings`](https://huggingface.co/datasets/weightspacelabs/theta-embeddings) |

---

<a id="origin-story"></a>
## 3. 開発の経緯 — なぜ Theta 単体では配布 LLM 分析に使えないのか

### 💡 発端の問い

ローカル LLM のエコシステムでは、量子化（GGUF）・無検閲化（Abliteration）・言語パッチ・MoE 改造・ファインチューニングが施された出所不明のモデルが日々大量に流通しています。しかし、**未知の重みファイルを「実際にロードして推論させる」行為自体が、悪意ある pickle や改変テンプレート、未知の挙動によるセキュリティリスク** を伴います。

そこで生まれたのが、次の仮説でした。

> **「Weight Space Labs の Theta を使えば、モデルを実行せずに重み空間へ射影するだけで、配布 LLM の出自・系統・改変（DNA）を丸裸にできるのではないか？」**

### 🧱 実運用で立ちはだかった「5 つの壁」

しかし、Theta をそのままローカル配布 LLM の実戦的な静的解析に組み込もうとすると、研究用基盤モデルと現場の解析ニーズの間に **5 つの決定的なギャップ** が存在することが判明しました。

| # | 直面した壁（Theta 単体の限界） | 現場で起きる問題 | `Model-Genome` の突破設計 |
|---:|---|---|---|
| **1** | **フォーマットの壁**<br /><sub>GGUF・量子化・分割シャード非対応</sub> | ローカル配布 LLM の主戦場は **GGUF（`Q4_K_M` / `IQ3_S` / `Q2_0` 等）** であり、PyTorch 浮動小数点 `state_dict` / `safetensors` 前提の Theta には直接入力できない。 | **Tier 1 独自 GGUF v2/v3 パーサ＋分割シャード統合エンジン** を構築。部分デコード・量子化構造幾何・`blake2b` 基準指紋により GGUF を高精度に系統鑑定。 |
| **2** | **規模とメモリ予算の壁**<br /><sub>50 GB 級モデル × 5.5 GB エンコーダ</sub> | 実機 LLM は 20〜52 GB 超に達し、Theta-1B 本体も 5.5 GB。同期解析のたびに全重みと Theta をロードすると即座に OOM・長時間フリーズする。 | **3 段階プログレッシブ解析（Stage 0 / 1 / 2）** を採用。Stage 1 は ≤ 200 MB・1〜3 秒で即時応答し、Theta 重みは載せず `ready` 待機。**Stage 2 非同期ジョブのみ** 64 テンソル / 64 MiB キャップ付きで Theta 128D 照合を実行。 |
| **3** | **フォレンジック解像度の壁**<br /><sub>大局的類似度 ≠ セキュリティ証拠</sub> | 128D 潜在距離は「似ている」ことは示せても、**pickle 悪意オペコード、Jinja インジェクション、破損 `.part`、拒否方向除去（Abliteration）、追加層・出力改変層、MoE 構成** のピンポイント証拠までは出せない。 | **Tier 1 フォレンジック監査群**（`pickle_scan` / `jinja_scan` / `patch_probes` / `expert_genre` / `security_audit` / `compare`）を整備し、層単位・テンソル単位の証拠とアーキテクチャブロックを直接紐付け。 |
| **4** | **オフライン・互換性・EXE 配布の壁**<br /><sub>実機環境での動作阻害</sub> | `transformers v5` での `ThetaConfig` 互換破綻、未登録テンソル名での `LAPEStore` 例外、PyTorch+Theta を単独 EXE に同梱すると数 GB に膨張する問題、さらにエアギャップ環境での自動通信禁止要件。 | 自己完結ワーカー `model_genome/theta/worker.py` による **完全オフライン直ロード**（`meta` デバイス＋`assign=True`）＋ **未登録キー向けゼロ LAPE フォールバック**＋約 34 MB の単独 EXE から外部 Python を安全に呼ぶ **`external_python` ブリッジ** を実装。未配置でも fail-closed で Tier 1 完結。 |
| **5** | **単一スコアの危険性**<br /><sub>ブラックボックス指標の誤解</sub> | 潜在類似度や「危険度 75%」といった単一指標に畳み込むと、誤検知や静的分析の限界（実推論との差）が隠蔽される。 | **5 軸レポート × 5 カテゴリ独立表示** を強制。DNA 一致率とセキュリティ評価を分離し、MoE 配置には「静的推定（実推論発火率ではない）」を常時明記。 |

### 🎯 結論：ハイブリッド DNA 解析への昇華

こうして `Model-Genome` は、**「Theta を単体で無理やり万能ツールにする」のではなく、「Tier 1 の厳密な非実行静的フォレンジックを土台に据え、Gate C2 を満たす safetensors/LoRA に対してのみ Stage 2 で Theta 128D 重み空間照合を安全に重ねる」** 2 層ハイブリッド・アーキテクチャとして完成しました。

---

<a id="architecture"></a>
## 4. ツールの仕組み（アーキテクチャ）

### システム全体構成図

```mermaid
flowchart TB
    Input["Local Model File(s)<br/>(.gguf / .safetensors / .pt / .bin)"]

    subgraph Guard["Zero-Execution Guard (model_genome/guard/)"]
        FG["file_guard.py<br/>Read-only mmap + SHA-256 Before/After"]
        PS["pickle_scan.py<br/>pickletools Opcode Audit"]
        SS["safetensors_scan.py<br/>Header Bounds &amp; EOF Check"]
        JS["jinja_scan.py<br/>chat_template Regex Audit"]
    end

    subgraph Stage1["Stage 0 + Stage 1: Fast Static Engine (Sync / &lt;= 200 MB / 1–3s)"]
        GGUF["gguf_reader &amp; gguf_shard<br/>v2/v3 Index + Multi-Shard Merge"]
        DNA["dna_diff.py<br/>blake2b + Quant Geometry Top-5"]
        SEC["security_audit &amp; patch_probes<br/>Abliteration / Added Layer / Output Alter"]
        MOE["expert_genre &amp; dequant<br/>Static MoE 6-Genre Affinity"]
        CMP1["compare.py (Stage 1)<br/>3-Point Seek Fingerprint Diff"]
    end

    subgraph Stage2["Stage 2: Deep Verify Async Jobs (1-at-a-time / HTTP 409 Guard / Cancelable)"]
        CMP2["Streamed Full blake2b<br/>4 MiB Buffer + Real-time Progress"]
        GATE{"Gate C2 &amp; Format?<br/>safetensors + Theta Ready"}
        THETA_IN["In-Process Worker<br/>model_genome/theta/worker.py"]
        THETA_EXT["EXE External Python Bridge<br/>subprocess (HF_HUB_OFFLINE=1)"]
        POP[("Theta Model + LAPE<br/>+ 50k population.parquet<br/>128D Cosine Top-5")]
    end

    subgraph App["Broker &amp; UI"]
        API["FastAPI Broker (model_genome/broker/app.py)<br/>25 REST Endpoints + Shutdown Hook"]
        UI["3-Pane Cyber UI (web/)<br/>Native Edge WebView2 EXE / Browser / CLI"]
    end

    Input --> FG
    FG --> PS & SS & JS
    FG --> GGUF
    SS & GGUF --> DNA & SEC & MOE & CMP1
    DNA & SEC & MOE & CMP1 --> API
    API -->|POST /api/jobs/deep-*| CMP2
    CMP2 --> GATE
    GATE -->|Source Python + wsl-theta| THETA_IN
    GATE -->|Frozen EXE + External Python| THETA_EXT
    THETA_IN & THETA_EXT --> POP
    POP --> API
    API <--> UI
```

### 3 段階プログレッシブ解析エンジン（Stage 0 / 1 / 2）

| Stage | 名称 | メモリ / 読込目安 | 所要時間目安 | 実行方式 | 処理内容 |
|---:|---|---|---|---|---|
| **Stage 0** | **Header Triage** | 数 MB | `< 0.2 s` | 同期 | フォーマット判定、GGUF/safetensors ヘッダ境界検査、分割シャード検出、破損 `.gguf.part` 検知、Jinja テンプレート監査、`controlvector` / `dflash2` 識別 |
| **Stage 1** | **Sampled Analysis** | ≤ 200 MB | `1 – 3 s` | 同期（`/api/analyze`, `/api/compare`） | MoE ゲート部分デコード（`F32`/`BF16`/`F16`/`Q8_0`/`Q4_0`/`IQ4_NL`/`Q4_K`/`Q6_K`）・真語彙プローブ、残差層サンプル拒否射影、シャード合算 DNA 鑑定、2 モデル比較の 3 点シーク指紋（23 GB × 2 を約 2 秒・RSS 235 MB）。Theta はロードせず `ready` 待機 |
| **Stage 2** | **Deep Verify** | 4 MiB ストリーム / 64 MiB キャップ | 非同期（進捗＋キャンセル可） | 非同期ジョブ（`/api/jobs/deep-*`） | 単体解析・厳密比較とも **mmap を使わない 4 MiB ストリーミング全量 `blake2b`**（51 GB 走査時もワーキングセット増分 ~62 MiB・チャンク進捗＆即キャンセル）、および safetensors 対象時の **Theta 128D 近傍照合**。同時 1 本制限（実行中・`cancelling` 中は HTTP 409） |

### Theta 実用化エンジニアリング（`model_genome/theta/worker.py` & `theta_adapter.py`）

- **完全オフライン直ロード**: `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` を強制し、`from_pretrained` を経由せず `torch.device("meta")` 上へ `ThetaModel` を構築してローカル `model.safetensors` を `load_state_dict(..., strict=True, assign=True)` で直接展開（`transformers v5` の `ThetaConfig` 互換問題を回避・約 0.06 秒でロード）。
- **未登録テンソルへの耐性（ゼロ LAPE フォールバック）**: `LAPEStore` に存在しない新アーキテクチャや草案モジュールのテンソル名には零ベクトル（`lape_dim=512`）を割り当て、オフライン解析を落とさず完走。
- **安全な読み込み上限**: 対象 safetensors は浮動小数点テンソルのみ最大 **64 テンソル / 合計 64 MiB** に上限設定して CPU 上へ安全にコピー。窓サンプリング上限（CPU 8 窓 / CUDA 32 窓）で決定的エンコードし、L2 正規化 128D ベクトルと `population.parquet` のコサイン類似度上位 5 件を算出。
- **凍結 EXE の `external_python` ブリッジ**: `dist/Model-Genome.exe`（約 34 MB）は重い `torch` / `wsl-theta` / `pyarrow` を同梱せず、依存ゼロの `worker.py` のみを内包。実行環境に `wsl-theta` + `pyarrow` 入り Python があれば自動検出し、子プロセス経由で JSONL 進捗イベントとキャンセル（プロセス強制停止含む）を橋渡しします。

#### Gate C2（Theta）ステータス遷移

| `runtime_state` | UI ステータス表示 | 状態の意味 |
|---|---|---|
| `running` | 🟢 `Theta (theta-1B) 起動中` | モデル 3 点＋`wsl-theta` ランタイム（`in_process` または `external_python`）が接続済み。Stage 2 で 128D 照合可能 |
| `staged_no_runtime` | 🟡 `Theta (...) 配置済・ランタイム未接続` | モデルファイルは揃っているが `wsl-theta` 未導入（Tier 1 静的検査で継続動作） |
| `incomplete` | 🟡 `Theta (...) ファイル不足` | `model.safetensors` / `lape.safetensors` / `population.parquet` の一部が欠損 |
| `missing` | ⚪ `Theta 未配置 (Tier 1 静的のみ)` | Theta 未配置（サイドバー「⚙ 設定」から任意ダウンロード可能・自動取得はしない） |

### 3 ペイン・7 ビュー Cyber UI 構成

- **左サイドバー**: ツール名・版表示・Theta 稼働ピル、7 ビューナビ、**⚙ 設定**、常設セキュリティ検査サマリ、諸元カード（`▶ Stage 2 厳密検証`・リアルタイム進捗バー・キャンセル・ハッシュコピー）、MoE プレビュー、`⏻ 終了` ボタン、折りたたみトグル。
- **中央ペイン（7 ビュー）**:
  1. **概要** — **2D SVG SF 構成図**（5 ブロックパイプライン・`ROUTER / GATING`・`RESIDUAL STREAM`・6 ジャンル二重六角形 MoE マトリクス・エキスパート構成ドーナツ・クリック連動）・KPI 4 枚・DNA 鑑定サマリ＆組成バー・5 軸サマリ・ファイル不変ガード・Gate C1/C2/C3 診断
  2. **アーキテクチャ** — `embed` / `ple` / `blocks` / `norm` / `head` のブロックフロー（クリックで右ドロワー連動）
  3. **DNA 鑑定** — 近縁モデル Top-5 テーブル・照合根拠（exact hash / quant structure / draft）・DNA 組成バー・**ローカル基準指紋の登録（`--enroll` 相当）/ 削除**
  4. **セキュリティ検査** — 5 カテゴリ重み検査の下に <code>supply_chain</code> 9 行（[見方](#supply-chain-nine)）・該当ブロックへジャンプ
  5. **エキスパート配置（MoE）** — 層切替・4 表示モード（ジャンル別 / 番号順 / 改変ヒート図 / 出力影響）・6 ジャンル絞り込み・個別詳細＆JSON コピー
  6. **レイヤー差分・比較** — 層別差分テーブル＋2 モデル静的比較フォーム（Stage 1 即時 / Stage 2 厳密比較）
  7. **無検閲・言語パッチ** — 拒否方向射影プロファイル＆語彙/LoRA/テンプレート証拠一覧
- **右ドロワー（3 タブ）**: `詳細`（選択ブロック＋5 軸レポート） / `重み・パッチ根拠` / `系譜・安全性`（Theta Gate C2 パネル＋ワンクリック Stage 2 実行ボタン＋ファイル不変ガード）。上部バーに **JP/EN 二言語切替**・Dark/Light サーフェス最適化・文字サイズ `A+`/`A-`・HTML/JSON レポート出力＆履歴 50 件を装備。

---

<a id="usage"></a>
## 5. 使い方（Quickstart & Usage）

### 動作環境

- **OS**: Windows 10 / 11（独自ウィンドウ EXE には標準搭載の Microsoft Edge WebView2 を使用）
- **Python**: `3.11+`（ソース起動・開発・ビルド時）
- **Tier 1 必須依存**: `fastapi`, `uvicorn[standard]`, `pydantic`, `pywebview`
- **Tier 2（Theta 128D）オプション依存**: `wsl-theta`, `pyarrow`（未導入でも Tier 1 は 100% 動作）

### A. ソースコードから起動（Python）

```powershell
git clone https://github.com/matrix9neonebuchadnezzar2199-sketch/Model-Genome.git
cd Model-Genome

# 必須依存をインストール
pip install -e ".[dev]"
# Wheel 単体でも web/ と data/references/ は同梱される（pyproject の force-include）

# ネイティブ WebView2 ウィンドウで起動（既定ポート 8765、使用中なら 8799 まで自動探索）
model-genome --serve --port 8765
```

外部ブラウザで開く場合、またはヘッドレス API サーバとして起動する場合:

```powershell
# 外部既定ブラウザで開く
model-genome --serve --port 8765 --browser

# ブラウザ・ウィンドウを開かず API サーバのみ起動（http://127.0.0.1:8765/）
model-genome --serve --port 8765 --no-browser
```

### B. 単独ポータブル EXE のビルドと起動

Python 環境のない Windows PC でも、`Model-Genome.exe` と隣の `models/` フォルダだけで動作します（Web UI・基準指紋・拒否方向辞書・版情報・`worker.py` を本体に同梱）。

```powershell
# ビルド（pyinstaller が必要）
pip install pyinstaller
python scripts/build_exe.py
```

生成されるポータブル構成:

```text
dist/
├── Model-Genome.exe  # 約 34 MB・--noconsole・ネイティブ WebView2 ウィンドウ
└── models/           # 任意: 分析用 Theta モデル・ログ・履歴・ローカル指紋の配置先
    └── README.txt
```

- **起動**: `dist\Model-Genome.exe` をダブルクリック（コンソール黒画面なしで専用ウィンドウが起動します）。
- **コマンドライン利用**:

```powershell
dist\Model-Genome.exe --version
dist\Model-Genome.exe --serve --port 8765 --no-browser
dist\Model-Genome.exe --analyze "D:\models\example.gguf"
dist\Model-Genome.exe --compare "D:\models\base.gguf" "D:\models\patched.gguf"
```

### C. CLI ワンショット解析・2 モデル比較・ローカル指紋登録・HTML/JSON 出力

GUI を開かずに JSON/HTML レポート出力やローカル指紋登録ができます（`model-genome` コマンド）。

```powershell
# 単一モデル静的解析（Stage 0+1 JSON / HTML 出力）
model-genome --analyze "D:\models\example.gguf" --out-json report.json --out-html report.html

# 2 モデル静的比較（両ファイルの SHA-256 不変を検証し、差分 JSON を出力）
model-genome --compare "D:\models\base.gguf" "D:\models\patched.gguf"

# ローカル基準指紋 DB へ GGUF を登録（--deep で全テンソル 4 MiB ストリーム blake2b）
model-genome --enroll "D:\models\my-base.gguf" --name "my-org/base-q4" --deep
```

### D. Tier 2（Theta 128D）の導入手順（任意）

> [!TIP]
> Theta は **完全オプション** です。未配置のままでも GGUF / safetensors の Tier 1 静的解析・MoE 分析・セキュリティ検査・2 モデル比較はすべて動作します。safetensors/LoRA に対する Stage 2 の 128D 重み空間照合を有効化したい場合のみ以下を実施してください。

1. **ランタイム導入**（EXE 利用時はシステムの Python 環境に導入しておけば自動橋渡しされます）:
   ```powershell
   pip install wsl-theta pyarrow
   ```
2. **Theta モデルの取得（GUI から簡単導入）**:
   - 左サイドバーの **`⚙ 設定`** を開きます。
   - `theta-200M`（2.6 GB） / `theta-1B`（5.5 GB・推奨） / `theta-3B`（14.9 GB）から選択してダウンロードします（進捗表示・キャンセル・削除・アクティブ切替対応）。
3. **オフライン手動配置する場合のディレクトリ構造**:
   ```text
   models/                          # EXE の場合は dist/models/（または LLM_DNA_THETA_CACHE）
   └── theta-1B/                    # theta-200M / theta-1B / theta-3B
       ├── model/
       │   ├── config.json
       │   └── model.safetensors
       ├── preprocessing/
       │   ├── lape.safetensors
       │   ├── lape_config.json
       │   └── lape_index.json
       └── population.parquet       # weightspacelabs/theta-embeddings より
   ```
4. **実行**: safetensors ファイルを解析した後、右ドロワーの Theta パネルから **「Stage 2 で Theta 128D 照合を実行」**（または諸元カードの **`▶ Stage 2 厳密検証`**）をクリックします。

### 安全な終了方法

- **ネイティブ WebView2 ウィンドウ起動時（既定 / EXE ダブルクリック）**: ウィンドウ右上の `×` ボタンを閉じるだけで、バックエンド `uvicorn` とプロセスが自動で完全終了します（ポート残留・ゾンビプロセスなし）。Stage 2 実行中は確認ダイアログが出ます（既定「いいえ」。「はい」でジョブをキャンセルして終了）。
- **ログ**: 常駐起動時は `models/model-genome.log`（2 MiB × 2 世代）に起動・例外・Stage 2 の開始/完了/失敗/キャンセル・終了理由を、ネイティブクラッシュ時のスタックを `models/model-genome-crash.log` に記録します。ウィンドウが消えた等の調査はまずここを確認してください。
- **外部ブラウザ起動時（`--browser`）**:
  - **ブラウザのタブを閉じただけではサーバプロセスは終了しません。**
  - 左サイドバー最下部の **`⏻ 終了`** ボタン（確認後終了）を押すか、起動コンソールで <kbd>Ctrl</kbd>+<kbd>C</kbd> を押してください。
  - ポート使用中エラーが出る場合は上記手順で終了後に再起動し、解消しない場合はタスクマネージャで `Model-Genome.exe`（開発時は `python.exe`）を終了してください。

---

<a id="api-and-config"></a>
## 6. 環境変数・REST API リファレンス

### 環境変数

| 環境変数 | 既定値 | 役割 |
|---|---|---|
| `LLM_DNA_MODELS_DIR` | `<repo>/models`（EXE 時は `dist/models`） | モデル一覧・Theta 配置の既定ルートを上書き |
| `LLM_DNA_THETA_CACHE` | （未設定） | Theta 探索先の最優先ディレクトリ（探索順: `LLM_DNA_THETA_CACHE` → `models_dir()` → `~/.cache/wsl-theta`） |
| `LLM_DNA_THETA_PYTHON` | （未設定） | 凍結 EXE から `worker.py` を呼び出す外部 Python インタプリタ実行パスを明示指定 |
| `MODEL_GENOME_DIALOG_DIR` | （未設定） | ファイル選択の初期フォルダ。`models/` に重みが無いときだけ使う |

### REST API 全 25 エンドポイント

<details>
<summary><strong>エンドポイント一覧を展開（FastAPI Broker: <code>model_genome/broker/app.py</code>）</strong></summary>

| Method | Path | 概要 |
|---|---|---|
| `GET` | `/api/version` | 版番号 JSON（正本 `pyproject.toml` から読取） |
| `GET` | `/api/diagnose` | 環境診断（Gate C1 / C2 Theta 稼働状態 / C3） |
| `GET` | `/api/models` | `models/` 配下の重みファイル再帰一覧（最大 200 件） |
| `POST` | `/api/pick-file` | ネイティブ Windows ファイル選択ダイアログ（WebView2 親付き / Win32 `GetOpenFileNameW`） |
| `GET` | `/api/references` | 組み込み＋ユーザー登録済み基準指紋の一覧 |
| `POST` | `/api/references/enroll` | ローカル GGUF をユーザー基準指紋 DB へ登録（4 MiB ストリーム全量対応） |
| `DELETE` | `/api/references/{model_id}` | ユーザー登録済み基準指紋の削除 |
| `POST` | `/api/analyze` | 単一モデル同期解析（**Stage 0+1**・`InspectionJobResult`） |
| `POST` | `/api/compare` | 2 モデル同期比較（**Stage 1** 3 点指紋・`ModelCompareResult`） |
| `POST` | `/api/jobs/deep-analyze` | **Stage 2** 非同期厳密検証＋Theta 128D 照合を開始（同時実行中は HTTP `409`） |
| `POST` | `/api/jobs/deep-compare` | **Stage 2** 非同期 2 モデル全量ストリーム比較を開始（同時実行中は HTTP `409`） |
| `GET` | `/api/jobs` | Stage 2 ジョブ一覧（`result` なし・新しい順。画面再読込時の再接続用） |
| `GET` | `/api/jobs/{job_id}` | Stage 2 ジョブのリアルタイム進捗・状態（`queued` / `running` / `cancelling` / `completed` / `cancelled` / `failed`）・完了結果を取得 |
| `POST` | `/api/jobs/{job_id}/cancel` | 実行中 Stage 2 ジョブのキャンセル要求（外部 Theta プロセスも安全停止） |
| `GET` | `/api/history` | 解析・比較履歴一覧（最新 50 件） |
| `GET` | `/api/history/{entry_id}` | 保存済み履歴エントリの詳細取得 |
| `DELETE` | `/api/history/{entry_id}` | 履歴エントリの削除 |
| `POST` | `/api/export/html` | 自己完結 HTML レポートの生成・出力 |
| `GET` | `/api/settings/theta` | Theta カタログ（200M / 1B / 3B）の配置状態・アクティブ版・サイズ一覧 |
| `POST` | `/api/settings/theta/select` | 使用する Theta バリアントの切替 |
| `POST` | `/api/settings/theta/download` | 指定 Theta バリアントの Hugging Face からのユーザー明示ダウンロード開始 |
| `GET` | `/api/settings/theta/download/{job_id}` | Theta ダウンロード進捗照会 |
| `POST` | `/api/settings/theta/download/{job_id}/cancel` | Theta ダウンロードのキャンセル |
| `DELETE` | `/api/settings/theta/{variant_id}` | 配置済み Theta バリアントのローカル削除 |
| `POST` | `/api/shutdown` | バックエンドサーバおよび独自ウィンドウのクリーン終了 |

</details>

---

<a id="verification"></a>
## 7. 検証・品質保証（QA）

変更は **ユニットテスト・能力プローブ（`TEST.py`）・All_Status ユーザーストーリー・フロントエンド JS 構文＆ハーネス** で検証します。Push / PR では `.github/workflows/ci.yml` が同じ検査と `ruff check` を実行します。**README に固定の pytest 件数や「全件 PASS」は書かず、手元または CI のログを正とします。** 手元 All_Status は [`docs/user-stories/summary.md`](docs/user-stories/summary.md) を正とします。Phase 13 の受入ゲート・スコープ外（リモート CI・手動目視・公開出荷）は [`docs/PHASE-13-supply-chain.md`](docs/PHASE-13-supply-chain.md) を参照してください。

```powershell
# 1. ユニット & API 統合テスト
python -m pytest -q

# 2. 能力プローブ（非実行・原本不変・MoE・比較・EXE 橋渡し・Stage 2 等）
python TEST.py

# 3. All_Status ユーザーストーリー QA（DNA-001〜029）
python scripts/run-user-story-tests.py

# 4. フロントエンド JS 構文（.github/workflows/ci.yml と同じくファイルごと）
node --check web/i18n.js
node --check web/schematic.js
node --check web/app.js

# 5. Node ハーネス
node tests/js/poll_job_harness.js
node tests/js/supply_chain_harness.js
```

---

<a id="repo-layout"></a>
## 8. プロジェクト構成 & ドキュメント索引

<details>
<summary><strong>ディレクトリ構造を表示</strong></summary>

```text
Model-Genome/
├── model_genome/
│   ├── guard/          # 非実行ガード (file_guard / pickle_scan / safetensors_scan / jinja_scan)
│   ├── parsers/        # GGUF v2/v3 パーサ (公式最新型 TQ1_0〜F8_E4M3 対応・未知量子化型の自律構造推論)・シャード統合・4 MiB ストリーム I/O
│   ├── scan/           # DNA 鑑定・2モデル比較・MoE (dequant/vocab_probe)・パッチ検出・セキュリティ監査・Stage 2 ジョブ・Theta 連携
│   ├── references/     # ローカル基準指紋登録・永続ストア (store.py)
│   ├── theta/          # 自己完結 Theta 128D ワーカー (worker.py)・カタログ・設定・明示ダウンロード管理
│   ├── schema/         # Pydantic レポート契約 (report.py)
│   ├── broker/         # FastAPI ローカルブローカー (app.py, 25 endpoints)
│   ├── applog.py       # 永続ローテーションログ (model-genome.log) & faulthandler クラッシュログ
│   ├── history.py      # 解析履歴 50 件永続化
│   ├── report_export.py# 自己完結 HTML レポート生成
│   ├── cli.py          # CLI (`model-genome`)・WebView2 ネイティブウィンドウ起動
│   ├── file_dialog.py  # モーダルファイル選択ダイアログ
│   └── paths.py        # ソースツリー／PyInstaller 凍結 EXE 両対応パス解決
├── web/                # 3 ペイン 7 ビュー SF Cyber UI (index.html / styles.css / app.js / schematic.js / i18n.js)
├── data/references/    # 基準構造指紋 (fingerprints.json) & 拒否方向辞書 (refusal_direction.json)
├── scripts/            # build_exe.py / launcher.py / user_story_catalog.py / run-user-story-tests.py
├── tests/              # pytest・JS ポーリングハーネス・合成 GGUF ビルダー
├── docs/               # 設計書・Phase 00–13 計画書・ER 設計ボード・All_Status・開発日記
├── TEST.py             # 能力プローブ (PROBE)
├── pyproject.toml      # 版番号・依存関係正本 (`v1.3.0`)
├── CHANGELOG.md        # Keep a Changelog 形式の履歴
├── README.md           # 日本語ドキュメント（本ページ）
└── README.en.md        # English Documentation
```

</details>

### 設計ドキュメント・開発記録

- 📘 **設計書索引**: [`docs/00-index.md`](docs/00-index.md)
- 🏛 **全体アーキテクチャ設計書**: [`docs/01-architecture.md`](docs/01-architecture.md)
- 📜 **API・データ契約書**: [`docs/02-data-contracts.md`](docs/02-data-contracts.md)
- ⚙️ **Phase 06（段階的分析 Stage 0/1/2）**: [`docs/PHASE-06-progressive-and-accuracy.md`](docs/PHASE-06-progressive-and-accuracy.md)
- 🧠 **Phase 07（Theta ランタイム接続・精度・EXE 橋渡し）**: [`docs/PHASE-07-runtime-and-precision.md`](docs/PHASE-07-runtime-and-precision.md)
- 🔬 **Phase 08–11（量子化デコード・指紋登録・出力＆履歴・v1.0）**: [`PHASE-08`](docs/PHASE-08-dequant-and-probes.md) · [`PHASE-09`](docs/PHASE-09-reference-enrollment.md) · [`PHASE-10`](docs/PHASE-10-export-and-history.md) · [`PHASE-11`](docs/PHASE-11-v1-release.md)
- 🛰 **Phase 12（Model-Genome UI・2D SVG SF 構成図・JP/EN）**: [`docs/PHASE-12-model-genome-ui.md`](docs/PHASE-12-model-genome-ui.md)
- 🔗 **Phase 13（サプライチェーン 9 項目・`supply_chain`）**: [`docs/PHASE-13-supply-chain.md`](docs/PHASE-13-supply-chain.md)
- ✅ **All_Status ユーザーストーリー QA**: [`docs/user-stories/README.md`](docs/user-stories/README.md)
- 📝 **変更履歴**: [`CHANGELOG.md`](CHANGELOG.md)

---

<a id="theta-references"></a>
## 9. 本家 Theta リンク・参考文献・謝辞

`Model-Genome` の Tier 2（重み空間 128D 潜在近傍照合）は、**Weight Space Labs** による基盤モデル **Theta** および公開重み埋め込みデータセットを活用しています。研究・開発元の公式リソースは以下をご参照ください。

### 🌐 Weight Space Labs — Theta 公式リンク

| リソース | リンク |
|---|---|
| **公式ブログ・技術解説** | [Weight Space Labs — Theta: A Foundation Model of Neural Networks](https://weightspacelabs.ai/theta/) |
| **公式 GitHub リポジトリ** | [`weightspacelabs/theta`](https://github.com/weightspacelabs/theta) |
| **PyPI パッケージ** | [`wsl-theta`](https://pypi.org/project/wsl-theta/) |
| **Hugging Face コレクション** | [`weightspacelabs/theta` Collection](https://huggingface.co/collections/weightspacelabs/theta) |
| **チェックポイント（200M / 1B / 3B）** | [`theta-200M`](https://huggingface.co/weightspacelabs/theta-200M) · [`theta-1B`](https://huggingface.co/weightspacelabs/theta-1B) · [`theta-3B`](https://huggingface.co/weightspacelabs/theta-3B) |
| **50k モデル潜在埋め込みデータセット** | [`weightspacelabs/theta-embeddings`](https://huggingface.co/datasets/weightspacelabs/theta-embeddings) |
| **評価用モデル Zoo** | [`weightspacelabs/eval-model-zoos`](https://huggingface.co/collections/weightspacelabs/eval-model-zoos) |

### 📚 関連研究（Weight Space Learning）

- **SANE** — Schürholt et al. ([arXiv:2406.09997](https://arxiv.org/abs/2406.09997))
- **HuggingSANE** — Falk et al. ([arXiv:2510.02096](https://arxiv.org/abs/2510.02096))
- **GeoSANE** — Hanna et al. ([arXiv:2603.23408](https://arxiv.org/abs/2603.23408))
- **WeightCLIP** — Asefaw et al. ([arXiv:2607.03551](https://arxiv.org/abs/2607.03551))
- **A Survey of Weight Space Learning** — Han et al. ([arXiv:2603.10090](https://arxiv.org/abs/2603.10090))

<details>
<summary><strong>Theta 公式 BibTeX 引用</strong></summary>

```bibtex
@article{wsl2026theta,
  author  = {Knyazev, Boris and Lutz, Urban and Falk, Damian and Jin, David and Asefaw, Aron and Meynent, L{\'e}o and Gr{\"a}vinghoff, Moritz and Ettling, Tobias and Tzevelekakis, Konstantinos and St{\"a}deli, Rico and Borth, Damian},
  title   = {Theta: A Foundation Model of Neural Networks},
  journal = {Weight Space Labs: Blog},
  year    = {2026},
  note    = {https://weightspacelabs.ai/theta/}
}
```

</details>

---

<a id="policy"></a>
## 10. 制約・セキュリティポリシー・バージョン管理

> [!WARNING]
> **静的推定・ヒューリスティックの限界について**
> - **MoE エキスパート配置** は重み・語彙親和性に基づく **静的推定** であり、実プロンプト入力時の推論発火率ではありません。
> - **無検閲（Abliteration）・パッチ兆候** は構造的・幾何的根拠の提示を目的としており、「無検閲である／安全である」の **断定や保証ではありません**。
> - **サプライチェーン 9 項目** はオフライン正規表現・文字列照合による **手がかり提示** です。マルウェア実体の検出、ネットワーク上の侵害証明、公式ベンダーテンプレートとの自動照合は行いません。**偽陽性・偽陰性があり得ます。**
> - 同フォルダの `tokenizer_config.json` / `Modelfile` は **256 KiB 超は読まず**、重みとの対応関係も保証しません。
> - 本ツールは **検体ダウンロード・有害リンクの配布・リモート IoC 解決** を行いません。
> - **`.pt` / `.bin` 形式** はセキュリティ確保のため `pickletools` による静的オペコード監査のみを行い、テンソル内容のデシリアライズは一切実行しません。

- **GGUF**: v2 と v3 を読む（テンソル数・KV 数はどちらも 64bit）。v1 は拒否する。
- **状態変更 API**: `POST` / `PUT` / `PATCH` / `DELETE` はヘッダ `X-Model-Genome-Request: 1` が必要。HTML フォームからは送れない。`Origin` がある場合はループバックかつ同一ポートだけを通す。
- **ライセンス**: リポジトリ直下の [`LICENSE`](LICENSE)。権利は保持したままで、再配布の許諾は書いていない。
- **ネットワーク境界**: 通常の解析経路は完全オフラインで動作します。外部通信はユーザーが「⚙ 設定」画面から明示的に Theta モデルをダウンロードした場合のみ発生します。
- **リポジトリ除外方針**: PyInstaller 成果物（`dist/`, `build/`, `*.exe`）、Theta 重み本体（`models/theta-*`）、およびユーザー解析対象のモデル重み（`*.gguf`, `*.safetensors`, `*.parquet`）は `.gitignore` により管理対象外です。
- **バージョン管理**: 版番号の正本は [`pyproject.toml`](pyproject.toml) の `[project].version`（現在 **`v1.3.0`**）であり、UI ヘッダー・CLI `--version`・`/api/version` はすべてここから単一参照します。

---

<div align="center">
  <sub>Built with strict Zero-Execution forensics &amp; powered by Weight Space Labs Theta · <a href="#toc">▲ 目次へ戻る</a> · <a href="README.en.md">🇺🇸 English Version</a></sub>
</div>
