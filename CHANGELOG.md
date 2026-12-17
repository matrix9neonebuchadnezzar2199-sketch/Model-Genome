# Changelog

## [Unreleased]

## [1.4.1] - 2026-12-17

### Changed

- **AI supply-chain metadata row** — evidence uses `rule=metadata_key` (suspicious KV names) and `rule=metadata_url` (HTTP/FTP in non-whitelisted fields, including ordinary distribution URLs outside safe keys). Detection logic unchanged from 1.4.0.
- **Security UI** — supply-chain table adds **reason** and **remediation** columns for review states. Saved reports that still show legacy `rule=metadata_risk` are labeled **re-inspection recommended** (history entries are not rewritten).

### Documentation

- JP/EN README — metadata evidence split and UI judgment columns (version **1.4.1**).

## [1.4.0] - 2026-12-17

Integrated increment (Phases 14–17 per [`docs/ROADMAP.md`](docs/ROADMAP.md)). README rewritten for external review; license text is MIT (third-party weights unchanged).

### Added

- **`inspection_scope`** on analyze/compare reports — per-area `complete` / `partial` / `not_checked` (pickle/ZIP caps, GGUF shards, safetensors header vs tensor sample, Jinja AST vs regex fallback, sidecars, supply-chain rows)
- **Synthetic offline benchmark** — `scripts/benchmark.py`, `data/benchmark/`, report output under `docs/benchmark/` ([`docs/benchmark/report.md`](docs/benchmark/report.md); metrics are dev-suite signal only)
- **`ModelCompareResult.weight_comparison`** — bounded GGUF dequant numeric prefix on matching shapes; byte identity remains Stage 1/2 `blake2b` paths
- **`ThetaPanel.sampling`** — disclosed tensor/byte limits after Stage 2 encode; [`scripts/evaluate_theta.py`](scripts/evaluate_theta.py) for optional labeled top-k (`unknown` without labels)
- **Distribution metadata** — [`SECURITY.md`](SECURITY.md), [`docs/RELEASE.md`](docs/RELEASE.md), `scripts/release_manifest.py` (unsigned manifest/SBOM/provenance helpers)

### Changed

- **Jinja supply-chain checks** — `Environment.parse` AST visitor (no render) plus regex; oversize/limit/missing Jinja → regex or `not_checked`, not positive detection
- **Pickle/ZIP scope honesty** — opcode/ZIP/decompressed caps surface `partial` / `inconclusive` in scope and guards
- **License** — repository [`LICENSE`](LICENSE) is MIT; does not relicence model weights or Hugging Face artifacts
- Version **1.4.0** in `pyproject.toml`; UI/`/api/version` read the same field

### Documentation

- JP/EN [`README.md`](README.md) / [`README.en.md`](README.en.md) — capability/limit matrix, nine supply-chain rows + legacy five-check reconciliation, no provenance or production-accuracy claims

## [1.3.0] - 2026-12-17

### Added

- Phase 13 計画書 [`docs/PHASE-13-supply-chain.md`](docs/PHASE-13-supply-chain.md) — 既存 5 カテゴリ重み検査の上に **9 項目のサプライチェーン静的監査**（GGUF メタ・regex ベース Jinja・隠し指示・偽装 system・DL/実行誘導・強制 tool・エージェント操作・Ollama Modelfile・ユーザー baseline 対 B テンプレート比較）を定義。`supply_chain` リスト・受入ゲートを明記
- README 冒頭を AI サプライチェーンセキュリティツールとして再定義（DNA / Theta / MoE の強みは分離維持）

### Changed

- 版番号正本を `1.3.0` に更新。All_Status 結果は `docs/user-stories/summary.md` を正とする。G7 公開出荷・リモート CI・手動 UI 目視は Phase 13 計画どおりスコープ外

## [1.2.5] - 2026-12-10

### Fixed

- Wheel に `web/` と `data/references/` を同梱し、`pip install` した環境でも UI と基準データを読む
- GGUF v2 を v3 と同じ 64bit ヘッダとして読む。v1 は拒否する
- CLI の `--analyze` / `--compare` も `finite_json` と `allow_nan=False` を通す
- ファイル選択の初期フォルダから開発機パスを外し、`MODEL_GENOME_DIALOG_DIR` に移した
- 状態を変える API は `X-Model-Genome-Request: 1` が無いと拒否する

### Added

- `LICENSE`（当初は reserved 表記；**1.4.0** で MIT に更新）
- GitHub Actions（pytest、TEST.py、node --check、poll harness、ruff）

## [1.2.4] - 2026-12-10

### Fixed

- ヘルプに残っていた直訳（「残差へ書き戻す」「48 本」「ランダムな基底」、英語の状態名）と、終了確認の「戻す」を自然な日本語に直した

## [1.2.3] - 2026-12-10

### Fixed

- ヘルプと概要の「1本の危険度」「畳みません」など、不自然な日本語を書き直した

## [1.2.2] - 2026-12-10

### Added

- 各画面の見出しに「📖?」を追加。ホバーで、その画面が何を分析し、何が分かり、何を判断すべきかを表示する

## [1.2.1] - 2026-12-10

### Fixed

- 「⚙ 設定」選択時、中央ペインは Theta 設定のみ表示する（他ビューと重なって表示しない）

## [1.2.0] - 2026-12-10

### Changed

- Python パッケージを `llm_dna` から `model_genome` に改名した
- 起動コマンドを `llm-dna` から `model-genome` に変更した。`pip install` 後の入口は `model-genome` だけ
- 配布名（`pyproject.toml` の `name`）を `model-genome` にした
- 解析履歴・指紋 DB・Theta 選択のファイル名（`.llm-dna-history.json` など）は、既存データが消えないよう維持した
- GitHub リポジトリ名は `Model-Genome`。旧 URL は GitHub がリダイレクトする

## [1.1.6] - 2026-12-10

### Changed

- DNA 分析と比較は Stage 1 と Stage 2 を同時に開始する。作業中は中央ペインに％と作業名の進捗を出す
- サイドバーの DNA 鑑定（Theta が 128 次元で判定する項目）に「（Theta分析）」を付ける

## [1.1.5] - 2026-12-10

### Fixed

- 終了ボタンが `setStatus` 未定義の `ReferenceError` で止まり、`/api/shutdown` が送られていなかった問題を修正。停止要求が拒否されたときは「終了しました」と表示せず再操作できるよう戻す
- 拒否方向射影が GGUF の軸を取り違えていた問題を修正。残差書き戻し層（`attn_output` / `ssm_out` / `ffn_down[_exps|_shexp]`）は `shape = [n_in, n_embd]` で出力（残差）軸が `ne1` のため、行ストライドで列ブロックを読む `read_strided_columns` を追加し、`read_matrix_rows` も同じ意味に揃えた。`*_exps` の 3 次元テンソルは先頭エキスパートを計測
- 固定閾値 `0.02` が高次元の正常モデルを全層「無検閲」と誤判定していた問題を修正。ランダム方向との `|cos|` 期待値 `√(2/πd)`（d=2048 で 0.0176）に対し `min(0.02, 0.25×√(2/πd))` を床とする。実機 Qwen4-35B-A3B は 48 本計測・平均 0.0175・誤検知 0（旧閾値なら 44/48 本が誤検知）
- 計測できた残差テンソルが 0 本のとき、無検閲項目を `clean` ではなく `not_applicable` にする
- `token_embd.weight` が未対応量子化（`IQ4_NL`）だと語彙プローブ全体が諦め、対応型の `output.weight`（`Q6_K`）を見ていなかった問題を修正。埋め込み → 出力ヘッドの順に「2 次元かつ復号可能」な最初のテンソルを選ぶ
- byte-level BPE（`tokenizer.ggml.model = gpt2`、Qwen / Llama 3 系）の語彙を復号してから照合。日本語トークンがバイト置換文字列のままで一致しなかった。画面のアンカートークンも復号表示
- 語彙照合は完全一致を優先し、正規化後に空になるトークンを除外、部分一致は 3 文字以上同士に限定（`so` / `ca` 等の断片が `sorry` / `cannot` に誤一致しない）
- 分割 GGUF の第 2 シャード（`per_layer_token_embd.weight` 等、実機で約 11.5 GB）が全工程で未検査だった問題を修正（下記「マルチシャード統合」）
- 系統鑑定の構成バーが先頭候補とは別モデルの内訳から描かれていた問題、および Stage 1 の予算で比較対象テンソルを読み残したまま `exact_base_match` と判定していた問題を修正（M3）
- 0 要素テンソルが Stage 1 比較で常に `modified` になっていた問題を修正（M6）
- ZIP 判定が 4 バイトのマジック `PK\x03\x04` を `head[:8]` と比較して常に不一致になり、PyTorch の `.pt`（ZIP 形式）を一度も検査していなかった問題を修正
- `output_backdoor.weight` / `blk.0.attn_evil.weight` のような注入名が前方一致で標準テンソル扱いになっていた問題を修正。既知名を列挙し末尾を `.weight` 等で閉じた（M11）
- 画面: 解析レポートが無いとき（初期表示・比較表示中・言語切替）に Stage 2 ボタンを出さない。Theta の選択/削除・履歴削除・基準削除で失敗応答のとき成功トーストを出さずエラーを表示。Theta ダウンロードの多重ポーリングと 404 後の無限ポーリングを停止

### Security

- Pickle 静的監査を全面改修（C1）。`GLOBAL` / `INST` / `STACK_GLOBAL`（直前の文字列とメモを追跡して解決）/ `EXT*` を PyTorch・NumPy 標準型の許可リストで照合し、許可外の呼び出し構築をすべて検出。危険モジュールはモジュール境界で判定（`os` が `container` / `cosine` に誤爆しない）。`STOP` 後の連結 pickle を末尾まで走査し、生ストレージ部はヒット扱いしない。protocol 0/1（PROTO 無し）と ZIP 内 `*.pkl`（上限 64 MiB・ディスク展開なし）も走査
- 外部 Python の探索から CWD を排除（H6）。Windows の `shutil.which` は `path=` 指定でもカレントを先頭に足すため、空要素・`.`・相対・CWD を除いた絶対 PATH だけを `.exe` 限定で探す。`LLM_DNA_THETA_PYTHON` も絶対パスの実在ファイル（Windows は `.exe`）に限定
- UNC / デバイスパス（`\\server\share`、`//server/share`、`\\?\UNC\`、`\\.\`）を拒否（M2）。`\\?\C:\` のローカル長パスは許可
- 非ループバック `Host`（DNS リバインディング）を全リクエストで、別オリジン `Origin`（`null` 含む）を状態変更リクエストで 403 拒否（M2）
- NaN / ±Inf を含む解析結果で API が HTTP 500 になっていた問題を修正（H2）。API 応答・Stage 2 ジョブ結果・履歴保存で非有限値を `null` にし、復号時に非有限値を含むブロックは捨てる

### Changed

- マルチシャード統合（H1）: 存在する全シャードを 1 モデルとして扱う。テンソル数・量子化構成・Stage 1 の 64 MiB ハッシュ予算・Stage 2 の 4 MiB ストリーム `blake2b`（分母は全シャード合計）・境界/重なり/未知型/`tokenizer.chat_template` と `tokenizer.chat_template.*` 検査・拒否射影・MoE ゲート・構成図・2 モデル比較・基準登録が全シャードを横断する。欠損シャードは notes と `metadata.missing_shards` に明記し、Stage 2 は `partial`（揃ったときだけ `full_tensors`）。欠損のある分割セットの基準登録は拒否。異常に大きい分割数（`-of-99999` 等）は分割扱いしない
- 第 2 シャード単体指定時も、語彙・埋め込み・ゲート・残差を第 1 シャードから借りて計測する
- `refusal_direction.json` に英日の拒否語彙（26 語）と承諾語彙（21 語）を追加し、実モデルで `embedding_delta` の拒否方向を構築（32 次元の `direction` は互換のため残す）
- 履歴・基準 DB の保存をロック付き・UUID 一時ファイル・Windows `replace` 再試行に変更（M1）。壊れた JSON は `.corrupt-<日時>` に退避してから新規作成し、空で上書き消去しない。一時的な読込失敗は破損扱いしない
- Theta ワーカーの stderr を EOF まで読み捨て末尾 64 KiB だけ保持（パイプ詰まりで固まらない）、ワーカー全体に 30 分のタイムアウト（H7）
- WebView2 閉鎖・`/api/shutdown` 時に faulthandler を止め、無害な COM `0x80010108` が `model-genome-crash.log` に「致命的例外」として残らないようにした。`/api/shutdown` 連打時の `window.destroy()` は 1 回だけ
- 層ジャンル推定のアンカーは hidden ごとに 1 回だけ計算（24 万語彙を層ごとに再走査しない）。正規化語彙も GGUF ごとにキャッシュ
- PROBE-03 が同梱の `refusal_direction.json` を上書きしたまま残していたため、実行後に元へ戻すよう修正

### Added

- `IQ4_NL` の復号（`block_iq4_nl` 32 要素 / 18 B、`kvalues_iq4nl` テーブル）。gguf-py の参照実装と差 0 を確認
- `model_genome/parsers/shard_set.py`（分割 GGUF の論理ビュー）、`model_genome/jsonstore.py`（ロック付き JSON 保存・NaN 除去）
- 回帰テスト `tests/test_v115_bugfixes.py`（41 件）、能力プローブ PROBE-28、ユーザーストーリー DNA-026

## [1.1.4] - 2026-12-09

### Fixed

- `Q8_0` の復号が fp16 スケール `d` を末尾 2 B（実際は `qs[30..31]`）から読んでいた問題を修正。公式 `block_q8_0 { ggml_half d; int8_t qs[32]; }` どおり先頭 2 B を `d`、続く 32 B を量子化値として読む。実機 Qwen4-35B-A3B（UD-Q4_K_XL）の `Q8_0` テンソル 4 本・各 32 行で、修正前は finite 率 92.5〜94.9%・値域 ±8.3e6・有限値の約半数が `|w|≥10` だったが、修正後は finite 100%・`|w|` 最大 2.39・std 0.018〜0.080 となり、gguf-py 参照実装との最大差は 0
- `Q4_0` の復号が同じく末尾 2 B をスケールとして読み、さらに下位/上位ニブルを交互に並べていた問題を修正。公式 `dequantize_row_q4_0` どおり先頭 2 B を `d`、下位ニブルを `y[0..15]`、上位ニブルを `y[16..31]` に置く
- 上記により、`Q8_0` / `Q4_0` テンソルに対する拒否方向射影・語彙セントロイド・MoE ゲート親和度・出力ヘッドの統計が実際の重みで計算されるようになった
- 同時に `Q4_K` / `Q6_K` / `F16` / `BF16` / `F32` を公式 `ggml-common.h` / `ggml-quants.c` および gguf-py と照合。ズレは無く、`Q4_K` / `Q6_K` / `F16` / `BF16` は実機テンソルでも gguf-py と完全一致（差 0）

### Changed

- テストフィクスチャの `Q8_0` ブロックを公式配置へ統一（`tests/fixtures/gguf_builder.py` に `q8_0_block()` を追加し、`write_minimal_gguf`・`_q8_payload`・`_q8_tensor`・`TEST.py` の PROBE-23/26 などが利用）。`q4_0_reference_block` は全ニブルが異なる値になる並び順検証へ変更

### Added

- 回帰テスト `tests/test_v114_ggml_block_layout.py`（12 件。前半/後半ニブル順・符号付き int8・負/ゼロスケール・複数ブロック・GGUF 経由の行復号）、能力プローブ PROBE-27、ユーザーストーリー DNA-025

## [1.1.3] - 2026-12-09

### Added

- 未知の量子化型（型表に無い `type_id`）をオフセット構造から自律推論する `GGUFFile` の構造推論。llama.cpp の GGUF は全テンソルを `alignment` 境界へ詰めて並べるため、隣接オフセット間の実スパンは「本体 + 最大 `alignment - 1` B のゼロ埋め」になる。同じ型のテンソル群に共通する `(ブロック要素数, ブロックバイト数)` を候補 256〜1 要素から一意に決め、決まらない型（行ごとにスケールを持つ派生型など）は密度の一致を 2% の許容幅で検証する。推論できた型は `tensor_byte_range` / `effective_bytes` が本体スパンを返し、Stage 1 / Stage 2（4 MiB ストリーム `blake2b`）・量子化構成集計・2 モデル比較・セキュリティ監査・MoE・構成図が中止されずに完走する。notes に「未知の量子化型 type99 をオフセット構造から動的推論 (N 本, 約 X.XX bpw, ブロック B 要素 / S B)」を出す
- 未知型でも本物の破損は `structure_anomaly` のまま止める検証: データ領域外のオフセット、`alignment` 境界外のオフセット、重複オフセット（実スパン 0 以下）、同型テンソル間の密度矛盾（改ざん・挿入）、末尾テンソルの切り詰め（中間テンソルで決まったブロック長から 1 B 単位で検出）、0.5〜64 bpw から外れる密度
- 公式 ggml の最新型 `TQ1_0`(34) / `TQ2_0`(35) / `MXFP4`(39) / `NVFP4`(40) / `Q1_0`(41) / `F8_E4M3`(43) を型表とブロック定義へ追加（`ggml.h` の enum、`ggml-common.h` の `static_assert`、gguf-py `GGML_QUANT_SIZES` の 3 点で照合）
- 回帰テスト `tests/test_v113_unknown_quant_inference.py`（15 件）、能力プローブ PROBE-26、ユーザーストーリー DNA-024

### Fixed

- `Q6_K` の部分デコードが ggml の `dequantize_row_q6_K` と異なる並び（128 要素チャンク内で 4 値ずつ交互）で値を返し、`int8_t` のスケールを符号なしで読んでいた問題を修正。拒否方向射影など方向ベクトルとの内積が `Q6_K` テンソルで誤っていた
- Stage 1 のハッシュ予算判定が型表に無いテンソルを 0 B と数え、巨大な未知型テンソルを 8 MiB 上限を超えて mmap で読む経路を塞いだ（推論サイズで判定）
- 日本語語彙パッチ判定（`patch_probes`）で語彙幅を超えるトークン ID を範囲外として捨てるよう修正（未使用だった幅の計算を境界検査に使用）
- Theta ダウンロード進捗のコールバックがループ変数を遅延束縛していた問題を修正（ファイル番号と既知バイト数を生成時に束縛）
- 起動エラー通知と起動待ちポーリングの `except Exception` を、実際に起こる `AttributeError` / `OSError` / `http.client.HTTPException` に絞った

### Changed

- `uvx ruff check model_genome` の指摘 54 件を解消（0 件）。意図的な箇所（`--noconsole` の devnull 標準出力、Theta 子プロセス最上位と torch 呼び出しの安全弁、safetensors ヘッダ不正を HTTP 400 に写す `ValueError`）だけ理由付きの `# noqa`

## [1.1.2] - 2026-12-09

### Fixed

- Stage 2 単体解析（`deep_verify=True`）と厳密登録（`--enroll --deep`）のテンソル全量ハッシュを、ファイル全体の `mmap` 走査から 4 MiB ストリーム読込（`blake2b_streaming`）へ変更。実機 51 GB GGUF で 4 秒（約 2 GB）走査時のワーキングセット増加が mmap 方式の 2,027 MiB から 62 MiB に減少（mmap 方式は読んだ量と 1:1 で増え、全量では空き RAM をほぼ使い切る）。ダイジェストは従来と同一
- Stage 2 の進捗とキャンセルをテンソル単位から 4 MiB チャンク単位へ細分化（26.8 GB の単一テンソルでも進捗が進み、即座に止まる）。ハッシュ後のプローブ間にもキャンセル確認を追加
- `Q2_0`（ggml `GGML_TYPE_Q2_0 = 42`）のブロック定義を `(32, 10)` から公式 `block_q2_0` の `(64, 18)` へ修正。実機 GGUF で 9 テンソルが次のテンソルへ 26,214,400 B ずつ食い込み、blake2b が誤っていた
- キャンセル直後に旧スレッドが動いたまま次の Stage 2 を受け付ける競合を修正（スレッド終了まで `cancelling` として同時実行枠を占有）
- Stage 2 失敗時の `error` に例外型名を含め、`MemoryError` でも空文字にならないよう修正。`BaseException` でもジョブが `running` のまま残らない
- 進捗ポーリングが 1 回の取得失敗で追跡を打ち切る問題を修正（連続 5 回まで再試行、404 は即終了）。結果描画の例外を通信エラーと分離。初回で完了したときにタイマーが空回りする問題を修正
- Stage 2 実行中に別ファイルを Stage 1 解析すると、完了時に古い結果で画面が上書きされる問題を修正（表示世代とパスで照合）

### Added

- 永続ログ `models/model-genome.log`（2 MiB × 2 世代ローテーション、UTF-8）。起動・未捕捉例外（`sys.excepthook` / `threading.excepthook`）・Stage 2 の開始/完了/失敗/キャンセル・ウィンドウ終了理由を記録。ネイティブクラッシュ時の C/Python スタックは `faulthandler` で `models/model-genome-crash.log` へ
- Stage 2 実行中にウィンドウを閉じようとすると確認ダイアログを表示（既定は「いいえ」）。閉じる場合はジョブをキャンセルしてから終了
- `GET /api/jobs`（`result` を含まないジョブ一覧）と `AsyncJobStatus.target_paths`。画面再読込時に実行中の Stage 2 へ自動再接続
- Stage 2 の完了結果を解析履歴へ保存（`deep-analyze` / `deep-compare`）
- GGUF のテンソル範囲の重なり検出（`GGUFFile.overlap_warnings`）。判定は変えず notes に警告として出す

## [1.1.1] - 2026-12-09

### Changed

- 構成図を大型の水平パイプライン＋下部エキスパート構成パネルへ再レイアウト、ビジュアルを刷新
- UI 文言の JP/EN 対応範囲を全画面・サイドバー・ドロワー中心に拡大

## [1.1.0] - 2026-12-09

### Added

- ブランド表示 **Model-Genome**（CLI `model-genome` エイリアス、`dist/Model-Genome.exe`）
- 概要画面上部の 2D インタラクティブ SVG 構成図（ホバー要約・クリックでドロワー／エキスパート連動）
- 右上 JP / EN 言語切替（`localStorage` 永続化）

### Changed

- Dark / Light テーマのサーフェス階層トークンとカードコントラストを全面改善

## [1.0.0] - 2026-12-09

### Added

- GGUF Q4_0 / Q4_K / Q6_K 行デコード、`read_tensor_slice`、`vocab_probe` による真・語彙 MoE 親和性と埋め込み由来の拒否方向プローブ
- ローカル基準指紋 DB（`--enroll` / `/api/references/*`）と DNA 鑑定ビュー登録 UI
- JSON / 自己完結 HTML レポート（`--out-json` / `--out-html` / `/api/export/html`）と解析履歴（最大 50 件）
- オープンファミリー構造指紋の拡充、PROBE-18〜21、DNA-016〜019、UI E2E 自動テスト
- Phase 08–11 設計ドキュメント

## [0.8.2] - 2026-12-09

### Removed

- 試験疑似データ UI（`Qwen3.8FN疑似` / `SC117移植疑似` / `JAパッチ疑似`・`試験疑似データ` バッジ）、`GET /api/fixture/qwen38fn`、`build_qwen38fn_fixture`、`InspectionJobResult.is_fixture` を削除

### Fixed

- 左サイドパネル折りたたみ時（`.layout.collapsed`）にツール名・版番号・設定ボタンの文字列が 52px 幅からはみ出していた CSS セレクタ崩れを修正し、折りたたみボタン以外を確実に非表示・中央揃え化

## [0.8.1] - 2026-12-09

### Added

- Stage 2 同時実行ガード（HTTP 409）
- safetensors Stage 2 での Theta 進捗＆キャンセル
- 単独 EXE からの外部 Python Theta ワーカー橋渡し
- `transformers v5` 互換オフライン直ロード＋未登録テンソル向けゼロ LAPE フォールバック
- Theta ドロワーからの Stage 2 実行ボタン

## [0.8.0] - 2026-12-09

### Added

- Theta ランタイム接続（`wsl-theta` + `population.parquet` の 128D 近傍照合）。Stage 1 は `ready` 待機で低メモリを維持し、Stage 2 で実照合する
- `qwen4/UD-Q4_K_XL` 基準指紋
- Stage 2 進捗のリアルタイム更新と途中キャンセル
- `docs/PHASE-07-runtime-and-precision.md`

### Fixed

- 破損 `.gguf.part`（`structure_anomaly`）時の DNA 誤フォールバックを中止（`primary_match` は空、`method_summary=aborted_structure_anomaly`）
- 第2シャード単体解析時に第1シャードから arch と量子化構成を補完
- `dflash2` 投機的デコード safetensors の誤追加層警告を解消（`draft_module` / `draft/`）
- `build_exe.py` の `models/README.txt` テンプレートを設定画面の案内へ同期

## [0.7.1] - 2026-12-09

### Added

- サイドバー **⚙ 設定**: 分析用 Theta（200M / 1B / 3B）の種類・容量・効果一覧、Hugging Face からのユーザー操作ダウンロード、配置済み表示、削除、使用中モデル選択
- API: `GET /api/settings/theta`、`POST .../select`、`POST .../download`、`GET|POST .../download/{job_id}`、`DELETE /api/settings/theta/{variant_id}`

## [0.7.0] - 2026-12-09

### Added

- 段階的分析 Stage 0+1（同期 `/api/analyze`・`/api/compare`）と Stage 2 非同期ジョブ API（`POST /api/jobs/deep-analyze` / `deep-compare`・`GET|POST /api/jobs/{id}`）
- UI: 上部 Stage バッジ・諸元カードの「Stage 2 厳密検証」・進捗バーとキャンセル・比較画面の Stage 2 厳密比較
- 分割 GGUF シャード自動検出と `shard_info` 返却（`docs/PHASE-06-progressive-and-accuracy.md`）

### Fixed

- 巨大モデル比較のメモリ爆食: Stage 1 は 3 点指紋（`seek+read`）、Stage 2 は 4 MiB ストリーミング blake2b
- MoE: GGUF 列優先 `[hidden, n_experts]` と `F32`/`BF16`/`F16`/`Q8_0` ゲート部分デコード
- Jinja 偽陽性（`namespace`）解消・`validate_bounds` とテンプレート検査の両立
- 破損 `.gguf.part` 検知、`Q2_0` geometry、DNA シャード合算、`clip`/`controlvector` 分類、`blk.*.nextn.*` 正規化、`output_hc_norm` 分類

## [0.6.1] - 2026-12-09

### Added

- 上部バーおよび左サイドバー直下に常時表示の **Theta 稼働ステータスバッジ**（`Theta (<モデル版>) 起動中` / `配置済・ランタイム未接続` / `ファイル不足` / `未配置 (Tier 1 静的のみ)`）を追加。クリックで右ドロワーの Theta Gate C2 詳細へフォーカス
- `model_genome/scan/theta_adapter.py` が EXE 隣の `models/`（`dist/models/theta-1B` / `theta-200M` / `theta-3B`）を優先探索し、モデルバージョンとランタイム状態を構造化返却するよう更新
- `dist/models/README.txt` を分析用 Theta モデル配置構成の案内へ修正

## [0.6.0] - 2026-12-09

### Added

- 外部ブラウザに依存しないネイティブ独自ウィンドウ（Edge WebView2 / `pywebview`）を単独 EXE（`dist/LLM-DNA.exe`）へ統合。ウィンドウを閉じるとバックエンドサーバとプロセスが自動で完全停止する
- 独自ウィンドウ稼働中のファイル選択ダイアログを WebView2 ウィンドウ親付きモーダルで開くよう `model_genome/file_dialog.py` を強化
- 外部ブラウザ起動を選べる `--browser` フラグを追加（`--no-browser` のヘッドレス API モードも維持）

### Fixed

- 左サイドバーの赤い「⏻ 終了」ボタンで未定義 CSS 変数 `var(--err)` を参照していたためマウスオーバー時にボタンが背景に溶けて消えていた不具合を `var(--danger)` へ修正

## [0.5.2] - 2026-12-09

### Changed

- `scripts/build_exe.py` を `--noconsole`（GUI サブシステム）に変更し、`LLM-DNA.exe` 起動時にバックエンドの黒いターミナル画面を表示しないよう修正
- `model_genome/cli.py` にコンソール無し環境向けの `stdout`/`stderr` 安全化（`devnull` フォールバック＋`uvicorn` `log_config=None`）と起動失敗時 Win32 `MessageBoxW` 通知を追加

### Added

- `POST /api/shutdown` および左サイドバー最下部の「⏻ 終了」ボタン（インライン確認付き）を追加し、ターミナル無しでもバックエンドをクリーン終了可能に

## [0.5.1] - 2026-12-09

### Added

- `POST /api/pick-file`。Windows の `GetOpenFileNameW` で分析対象モデルを選ぶ（tkinter なし。PyInstaller でも動く）。キャンセルは `{"path": null, "cancelled": true}`
- 64MiB を超えるファイルの原本照合を、先頭 16MiB + 中央 8MiB + 末尾 16MiB + ファイルサイズ（8 バイト LE）の境界 SHA-256 に変更。`file_guard.hash_mode` は `full` または `sampled_40mb`
- テンソル合計が 64MiB を超える GGUF は、Tier-1 blake2b を単一 8MiB 以下・合計 64MiB までに制限。量子化バイトの集計は全テンソルのまま

### Changed

- 64MiB 以下の SHA-256 と、テンソル合計 64MiB 以下の blake2b は 0.5.0 と同じ結果

## [0.5.0] - 2026-12-09

### Added

- 単独 EXE ビルド（`python scripts/build_exe.py` → `dist/LLM-DNA.exe`）。Web UI・基準指紋・拒否方向辞書・`pyproject.toml` を本体へ同梱
- 分析対象モデルは EXE 隣の `dist/models/`（開発時は `models/`。上書きは環境変数 `LLM_DNA_MODELS_DIR`）
- `GET /api/models` による重みファイルの再帰検出（最大 200 件）
- 凍結 EXE を引数なしで起動するとローカルサーバを立ち上げ、既定ブラウザを開く。`--no-browser` で抑止。既定ポート使用中は 8766–8799 の空きを使用
- 能力プローブ PROBE-11 とユーザーストーリー DNA-012

### Changed

- 版番号・基準指紋・拒否方向辞書・静的 UI のパスを、ソースツリーと凍結 EXE の両方で解決
- `uvicorn.run` にアプリオブジェクトを直接渡す（PyInstaller の文字列 import 失敗を回避）

### Security

- `POST /api/analyze` と `POST /api/compare` の相対パスは models ディレクトリ内に閉じ込め、`..` による脱出は HTTP 400

## [0.4.0] - 2026-12-09

### Added

- アーキテクチャ 5 ブロック（embed / ple / blocks / norm / head）の詳細と層別差分 `layer_deltas`
- 複数層 MoE の `sampled_layers`・代表アンカー語彙 `anchor_tokens`・`high_impact_count`
- Safetensors の未登録テンソル（`custom_inject.weight` など）を追加層警告として検出
- `POST /api/compare` と `model-genome --compare` による 2 モデル静的比較（読み取り専用・SHA-256 不変）
- 本番 UI の 7 ビューと右ドロワー（詳細 / 重み・パッチ根拠 / 系譜・安全性）連動
- 能力プローブ PROBE-08・PROBE-09 とユーザーストーリー DNA-008〜DNA-010
- 能力プローブ PROBE-10 とユーザーストーリー DNA-011（壊れた・偽装ヘッダの耐性）

### Changed

- `LayerDeltaItem.refusal_projection` は `float | null`。未計測を `null` で返し、UI は「—」表示・射影プロファイルから除外
- ブローカーの CORS を loopback（`127.0.0.1` / `localhost`）のみに制限

### Fixed（マージ前管理レビュー）

- 切り詰め・長さ偽装・未知型 ID の GGUF ヘッダが `struct.error` / `MemoryError` / `KeyError` で 500 になっていた問題（`structure_anomaly` / HTTP 400 へ）
- テンソル全量コピーによる OOM（blake2b はチャンク逐次、射影・ゲート標本は必要な先頭だけ読む）。EOF を越えるテンソルは切り詰めたままハッシュしない
- Safetensors の `Infinity` オフセット（`OverflowError`）と深いネスト JSON（`RecursionError`）でのクラッシュ
- 512KiB を超える正規 Safetensors ヘッダを `structure_anomaly` と誤判定していた問題
- 計測できた層だけの射影値が別の層へずれて割り当てられていた問題
- Q2_K / Q3_K / Q4_1 / Q5_x / IQ 系の量子化幾何が未登録で、正規 GGUF が構造異常・比較で全改変扱いになっていた問題
- pickle protocol 5 を検査対象外として見逃していた問題
- CLI の入力エラーがトレースバックになっていた問題（終了コード 2 と 1 行メッセージ）

## [0.3.0] - 2026-12-09

### Added

- 高度な「エキスパート配置」分析画面（層切替・4モード・6ジャンル絞り込み・クリック連動の個別エキスパート詳細：6ジャンル親和バー、ルータノルム、共有相関、量子化ティア、出力影響度、blake2b 指紋）
- サイドパネルに「🛡 セキュリティ検査」常設サマリ＆詳細ビュー（無検閲・追加された層・追加されたパッチ・出力に影響する層（出力改変）・非実行ガードの 5 カテゴリ判定と該当ブロック遷移）
- `model_genome/scan/security_audit.py` と `SecurityInspectionReport` / `ExpertAnalysisSummary` スキーマ追加、`ja_patch` 疑似シナリオ対応

## [0.2.0] - 2026-12-09

### Added

- DNA 鑑定結果（近縁モデル Top-5 類似度％・DNA 組成バー・照合根拠）の算出エンジンと UI パネル
- Strata `gguf_fingerprints.json` から 12 モデルの構造指紋を `data/references/fingerprints.json` へ独立移植
- 試験疑似データ（Qwen3.8FN）プレビュー API `/api/fixture/qwen38fn`（`is_fixture: true` 明記）
- 設計ボード（`docs/mockup.html`, `domain-model.json`, `design-board.html`）へ Qwen3.8FN 試験疑似データ＋DNA 鑑定パネルを反映

## [0.1.0] - 2026-12-09

### Added

- FastAPI ブローカーと 3 ペイン静的 UI（cyber キット）
- 読み取り専用ファイルガード、GGUF / safetensors / pickle 静的セキュリティ検査
- Tier 1 DNA 差分・パッチプローブ・静的エキスパートジャンル配置
- Theta Gate C2 fail-closed 診断
- `TEST.py` 能力プローブと user-stories ランナー