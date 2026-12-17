"""User story definitions — CSV is generated."""
from __future__ import annotations

STORIES = [
    {
        "story_id": "DNA-001",
        "epic": "解析",
        "feature": "DNA分析 API",
        "route": "/",
        "persona": "解析者",
        "user_story": "モデルパスを指定して静的 DNA 分析を実行したい",
        "precondition": "ブローカー起動済み",
        "steps": "1. パス入力 2. DNA分析クリック 3. 5軸とフロー表示",
        "expected_behavior": "HTTP 200、job.status=completed、axes 5項目が返る",
        "apis": "POST /api/analyze",
        "impl_status": "implemented",
        "test_method": "api",
    },
    {
        "story_id": "DNA-002",
        "epic": "診断",
        "feature": "diagnose",
        "route": "/",
        "persona": "解析者",
        "user_story": "Theta ゲートの利用可否を起動時に知りたい",
        "precondition": "ブローカー起動済み",
        "steps": "GET /api/diagnose",
        "expected_behavior": "gates.C1.available=true",
        "apis": "GET /api/diagnose",
        "impl_status": "implemented",
        "test_method": "api",
    },
    {
        "story_id": "DNA-003",
        "epic": "安全",
        "feature": "非実行",
        "route": "TEST.py",
        "persona": "QA",
        "user_story": "解析で元ファイルが変わらないことを保証したい",
        "precondition": "合成 GGUF",
        "steps": "PROBE-01 実行",
        "expected_behavior": "file_guard.unchanged=true",
        "apis": "",
        "impl_status": "implemented",
        "test_method": "unit",
    },
    {
        "story_id":     "DNA-004",
        "epic": "UI",
        "feature": "版表示",
        "route": "/",
        "persona": "解析者",
        "user_story": "ツール名直下に版を常時見たい",
        "precondition": "UI 読込",
        "steps": "GET /api/version を UI が fetch",
        "expected_behavior": "サイドバーに v1.4.0（GET /api/version と get_version() が一致）",
        "apis": "GET /api/version",
        "impl_status": "implemented",
        "test_method": "unit",
        "test_refs": "tests/test_ui_e2e.py;tests/test_dna_lineage.py::test_api_version_and_no_fixture_endpoint",
    },
    {
        "story_id": "DNA-005",
        "epic": "鑑定",
        "feature": "近縁モデル Top-5 ％鑑定",
        "route": "/",
        "persona": "解析者",
        "user_story": "どのモデルに何％近いかと DNA 組成バーを一目で確認したい",
        "precondition": "モデル解析実行",
        "steps": "POST /api/analyze",
        "expected_behavior": "dna_lineage.top_candidates と composition が返り UI に描画される",
        "apis": "POST /api/analyze",
        "impl_status": "implemented",
        "test_method": "api",
    },
    {
        "story_id": "DNA-006",
        "epic": "安全検査",
        "feature": "サイドパネル セキュリティ検査",
        "route": "/",
        "persona": "解析者",
        "user_story": "無検閲・追加された層・追加されたパッチ・出力改変層をサイドパネルから確認したい",
        "precondition": "解析完了",
        "steps": "サイドパネルのセキュリティ検査サマリまたはナビをクリック",
        "expected_behavior": "security_inspection の 5 カテゴリ判定と影響層・テンソルが表示される",
        "apis": "POST /api/analyze",
        "impl_status": "implemented",
        "test_method": "api",
    },
    {
        "story_id": "DNA-007",
        "epic": "MoE分析",
        "feature": "エキスパート個別ブロック詳細",
        "route": "/",
        "persona": "解析者",
        "user_story": "各エキスパートの6ジャンル親和性・ルータノルム・出力影響度を個別に調べたい",
        "precondition": "MoEモデル解析完了",
        "steps": "エキスパート配置で任意セルをクリック",
        "expected_behavior": "選択セルの genre_scores / router_norm / output_impact が詳細パネルに表示される",
        "apis": "POST /api/analyze",
        "impl_status": "implemented",
        "test_method": "api",
    },
    {
        "story_id": "DNA-008",
        "epic": "深層検査",
        "feature": "ブロック詳細・層別差分",
        "route": "/",
        "persona": "解析者",
        "user_story": "5 ブロックのテンソル数・要約と層別差分を確認したい",
        "precondition": "GGUF 解析完了",
        "steps": "1. POST /api/analyze 2. flow と layer_deltas を確認",
        "expected_behavior": "flow が embed|ple|blocks|norm|head の 5 件で各ノードに tensor_count と summary があり、layer_deltas が返る",
        "apis": "POST /api/analyze",
        "impl_status": "implemented",
        "test_method": "api",
    },
    {
        "story_id": "DNA-009",
        "epic": "比較",
        "feature": "2 モデル静的比較",
        "route": "/",
        "persona": "解析者",
        "user_story": "原版と改変版を実行せず突き合わせ、差分層と原本不変を確認したい",
        "precondition": "比較する 2 ファイルがローカルにある",
        "steps": "1. path_a と path_b を指定 2. POST /api/compare または model-genome --compare",
        "expected_behavior": "identical_tensors / modified_tensors / added_in_b / output_altering_changes / layer_diffs が返り両ファイルの SHA-256 は不変。欠ファイルは HTTP 400",
        "apis": "POST /api/compare",
        "impl_status": "implemented",
        "test_method": "api",
    },
    {
        "story_id": "DNA-010",
        "epic": "UI",
        "feature": "7 ビューと右ドロワー",
        "route": "/",
        "persona": "解析者",
        "user_story": "7 ビューを切り替え、ブロック選択で右ドロワーが連動することを確認したい",
        "precondition": "解析結果を表示済み",
        "steps": "1. ナビ 0–6（概要・アーキテクチャ・DNA 鑑定・セキュリティ検査・エキスパート配置・レイヤー差分・パッチ）を切替 2. アーキテクチャでブロックを選び右ドロワーの詳細・根拠・系譜を確認",
        "expected_behavior": "7 ビューが切り替わり、選択ブロックの詳細が右ドロワー 3 タブに反映される",
        "apis": "POST /api/analyze",
        "impl_status": "implemented",
        "test_method": "unit",
    },
    {
        "story_id": "DNA-011",
        "epic": "安全",
        "feature": "壊れた・偽装ヘッダの耐性",
        "route": "/",
        "persona": "解析者",
        "user_story": "切り詰め GGUF や偽装 safetensors ヘッダを渡しても、落ちずに構造異常として報告してほしい",
        "precondition": "切り詰め GGUF・Infinity オフセット・深いネストの safetensors を用意",
        "steps": "1. POST /api/analyze に切り詰め GGUF を渡す 2. Infinity オフセットの safetensors を渡す 3. 深いネストのヘッダ 2 本で POST /api/compare",
        "expected_behavior": "1・2 は HTTP 200 で security_assessment=structure_anomaly。3 は HTTP 400。どれも 500 やトレースバックにならない",
        "apis": "POST /api/analyze, POST /api/compare",
        "impl_status": "implemented",
        "test_method": "unit",
    },
    {
        "story_id": "DNA-012",
        "epic": "配布",
        "feature": "/models 自動検出と単独 EXE 同梱資産",
        "route": "/",
        "persona": "解析者",
        "user_story": "EXE 隣の models にある重みを自動検出し、相対パスで解析したい",
        "precondition": "models ディレクトリに GGUF がある。基準指紋と Web UI は本体同梱",
        "steps": "1. GET /api/models 2. 相対ファイル名で POST /api/analyze 3. ../ で POST /api/analyze",
        "expected_behavior": "gguf が一覧に入り README.txt は除外される。相対パス解析は HTTP 200。ディレクトリ脱出は HTTP 400",
        "apis": "GET /api/models, POST /api/analyze",
        "impl_status": "implemented",
        "test_method": "api",
    },
    {
        "story_id": "DNA-013",
        "epic": "比較",
        "feature": "Stage 2 厳密検証の進捗・キャンセル",
        "route": "/",
        "persona": "解析者",
        "user_story": "Stage 2 厳密検証の進み具合を見ながら、途中で止めたい",
        "precondition": "比較する 2 ファイルがある",
        "steps": "1. Stage 2 厳密比較を開始する 2. 進捗が更新されることを確認する 3. キャンセルする",
        "expected_behavior": "進捗が 0 より進み、キャンセル後のジョブ status=cancelled。完走時は analysis_stage=stage2_full",
        "apis": "POST /api/jobs/deep-compare, GET /api/jobs/{id}, POST /api/jobs/{id}/cancel",
        "impl_status": "implemented",
        "test_method": "unit",
    },
    {
        "story_id": "DNA-014",
        "epic": "設定",
        "feature": "Theta モデル管理",
        "route": "/",
        "persona": "解析者",
        "user_story": "設定画面で Theta の種類・容量・効果を見て、ダウンロード・使用中・削除をしたい",
        "precondition": "ブローカー起動済み。自動ダウンロードはしない",
        "steps": "1. サイドバーの設定を開く 2. theta-200M / theta-1B / theta-3B の種類・容量・効果を確認する 3. ダウンロード・使用中選択・削除を操作する",
        "expected_behavior": "GET /api/settings/theta が HTTP 200 で 3 種類（容量・効果付き）を返す。ダウンロード・使用中選択・削除ができる",
        "apis": "GET /api/settings/theta, POST /api/settings/theta/select, POST /api/settings/theta/download, DELETE /api/settings/theta/{variant_id}",
        "impl_status": "implemented",
        "test_method": "api",
    },
    {
        "story_id": "DNA-015",
        "epic": "比較",
        "feature": "Stage 2 同時実行上限ガード",
        "route": "/",
        "persona": "解析者",
        "user_story": "Stage 2 の重複起動を HTTP 409 で防ぎ、先のジョブが終わってから再実行したい",
        "precondition": "Stage 2 ジョブが queued または running",
        "steps": "1. POST /api/jobs/deep-analyze でジョブを開始する 2. 完了前にもう一度 POST する 3. 先のジョブをキャンセルして再 POST する",
        "expected_behavior": "重複起動を HTTP 409 で防止する。キャンセル後の再実行は HTTP 200",
        "apis": "POST /api/jobs/deep-analyze, POST /api/jobs/deep-compare, POST /api/jobs/{id}/cancel",
        "impl_status": "implemented",
        "test_method": "api",
    },
    {
        "story_id": "DNA-016",
        "epic": "指紋",
        "feature": "ローカル基準指紋の登録",
        "route": "/",
        "persona": "解析者",
        "user_story": "手元の正規 GGUF をローカル基準指紋 DB に登録し、直後の DNA 鑑定で 100% 一致させたい",
        "precondition": "登録する GGUF がローカルにある",
        "steps": "1. POST /api/references/enroll で model_id を登録する 2. POST /api/analyze する 3. DELETE /api/references/{model_id} で削除する",
        "expected_behavior": "登録直後は tensor_blake2b で primary_match がその ID、primary_pct=100。削除後は一覧から消える。不正 model_id は HTTP 400。原本バイトは不変",
        "apis": "POST /api/references/enroll, DELETE /api/references/{model_id}, POST /api/analyze",
        "impl_status": "implemented",
        "test_method": "api",
    },
    {
        "story_id": "DNA-017",
        "epic": "出力",
        "feature": "HTML / JSON レポート出力",
        "route": "/",
        "persona": "解析者",
        "user_story": "解析結果を自己完結 HTML と JSON で残し、ファイル名由来のスクリプトが実行されないようにしたい",
        "precondition": "解析または比較結果がある",
        "steps": "1. POST /api/export/html に kind=analyze と payload を渡す 2. ノートに script タグを含めて出力を確認する",
        "expected_behavior": "HTTP 200 で html が返る。script タグはエスケープされ生の <script> は含まれない。kind 不正や壊れた payload は HTTP 400",
        "apis": "POST /api/export/html",
        "impl_status": "implemented",
        "test_method": "api",
    },
    {
        "story_id": "DNA-018",
        "epic": "履歴",
        "feature": "解析履歴の保存と削除",
        "route": "/",
        "persona": "解析者",
        "user_story": "過去の解析結果を最大 50 件まで開き直し、不要な履歴を削除したい",
        "precondition": "解析を 1 回以上実行済み",
        "steps": "1. POST /api/analyze する 2. GET /api/history と GET /api/history/{entry_id} を見る 3. DELETE /api/history/{entry_id}",
        "expected_behavior": "解析が履歴の先頭に kind=analyze で残る。51 件目で最古が落ち、件数は 50。削除後の GET は HTTP 404",
        "apis": "GET /api/history, GET /api/history/{entry_id}, DELETE /api/history/{entry_id}, POST /api/analyze",
        "impl_status": "implemented",
        "test_method": "api",
    },
    {
        "story_id": "DNA-019",
        "epic": "指紋",
        "feature": "登録済み基準指紋の一覧",
        "route": "/",
        "persona": "解析者",
        "user_story": "ローカルに登録した基準指紋の ID・ハッシュ数・repo を一覧し、無い ID の削除は失敗してほしい",
        "precondition": "ブローカー起動済み",
        "steps": "1. GET /api/references 2. 登録後にもう一度 GET する 3. 存在しない ID を DELETE する",
        "expected_behavior": "HTTP 200 で user 配列が返る。登録した model_id が一覧に入る。未登録 ID の DELETE は HTTP 404",
        "apis": "GET /api/references, DELETE /api/references/{model_id}",
        "impl_status": "implemented",
        "test_method": "api",
    },
    {
        "story_id": "DNA-020",
        "epic": "比較",
        "feature": "Stage 2 単体解析のストリーム全量ハッシュ",
        "route": "/",
        "persona": "解析者",
        "user_story": "51GB 級 GGUF でも Stage 2 中にメモリと画面が固まらず、巨大テンソルの途中でも進捗と停止が効いてほしい",
        "precondition": "GGUF が 1 本ある",
        "steps": "1. analyze_path(deep_verify=True) を実行する（mmap ハッシュを禁止した状態） 2. 単一テンソルをチャンク 64B で走査し on_progress を記録する 3. 3 チャンク目で cancel_check を True にする",
        "expected_behavior": "Stage 2 の blake2b が Stage 1 と一致し mmap ハッシュは呼ばれない。進捗は 64,128,192 バイトで発火し、3 チャンク目の直後に InterruptedError で止まる",
        "apis": "POST /api/jobs/deep-analyze, GET /api/jobs/{job_id}",
        "impl_status": "implemented",
        "test_method": "unit",
    },
    {
        "story_id": "DNA-021",
        "epic": "安全",
        "feature": "Q2_0 ブロック定義とテンソル重なり警告",
        "route": "/",
        "persona": "解析者",
        "user_story": "Q2_0 混在の GGUF でもテンソル境界を正しく読み、型表の誤りは重なり警告として気づきたい",
        "precondition": "宣言サイズが実体より大きいテンソルを含む GGUF",
        "steps": "1. GGML 型 42 の Q2_0 テンソル [640,2560,512] の expected_bytes を見る 2. 重なりのある GGUF を POST /api/analyze する",
        "expected_behavior": "Q2_0 は 235,929,600 バイト（64 要素 18B）。重なりは notes に tensor overlap として出るが、security_assessment は structure_anomaly にならない",
        "apis": "POST /api/analyze",
        "impl_status": "implemented",
        "test_method": "unit",
    },
    {
        "story_id": "DNA-022",
        "epic": "比較",
        "feature": "Stage 2 ジョブの失敗表示・キャンセル競合防止・一覧と履歴",
        "route": "/",
        "persona": "解析者",
        "user_story": "Stage 2 が失敗したら原因の型が分かり、キャンセル直後の二重実行を防ぎ、画面を再読込しても実行中ジョブへ戻りたい",
        "precondition": "ブローカー起動済み、GGUF が 1 本ある",
        "steps": "1. MemoryError を投げる Stage 2 を POST する 2. 停止に時間のかかる Stage 2 を POST してキャンセルし、直後に再 POST する 3. 正常な Stage 2 を完走させて GET /api/jobs と GET /api/history を見る",
        "expected_behavior": "失敗ジョブの error は MemoryError。キャンセル直後は status=cancelling で再 POST は HTTP 409、スレッド終了後に cancelled。完走ジョブは GET /api/jobs に target_paths 付き・result なしで載り、履歴先頭に stage2_full が残る",
        "apis": "POST /api/jobs/deep-analyze, POST /api/jobs/{job_id}/cancel, GET /api/jobs, GET /api/jobs/{job_id}, GET /api/history",
        "impl_status": "implemented",
        "test_method": "api",
    },
    {
        "story_id": "DNA-023",
        "epic": "安全",
        "feature": "永続ログとクラッシュダンプ",
        "route": "/",
        "persona": "解析者",
        "user_story": "ウィンドウが突然消えても、後から原因をログで追えるようにしたい",
        "precondition": "models ディレクトリが書き込み可能",
        "steps": "1. 常駐起動（setup_logging）する 2. ワーカースレッドで未捕捉例外を起こす 3. models/model-genome.log と models/model-genome-crash.log を確認する",
        "expected_behavior": "model-genome.log に起動行と uncaught exception in thread（トレースバック付き）が残る。faulthandler が有効で crash ログが作られる。ローテーションは 2MiB × 2 世代",
        "apis": "",
        "impl_status": "implemented",
        "test_method": "unit",
    },
    {
        "story_id": "DNA-024",
        "epic": "安全",
        "feature": "未知の量子化型をオフセット構造から自律推論",
        "route": "/",
        "persona": "解析者",
        "user_story": "型表に無い最新・将来の量子化型を含む未知モデルでも、解析を中止せずに構造を検証し、本物の破損や切り詰めだけは確実に止めてほしい",
        "precondition": "GGML 型 99（未登録）のテンソル 3 本と Q8_0 2 本を 32B 境界詰めで並べた GGUF",
        "steps": "1. POST /api/analyze で Stage 1 を実行する 2. Stage 2（deep_verify）と同一ファイル同士の比較（stage1 / stage2_full）を実行する 3. 末尾の未知型テンソルを 1,200B 切り詰めたファイルと、中間テンソルの実体を 2 倍に水増ししたファイルを解析する 4. 型 34/35/39/40/41/43 の ggml 定義を確認する",
        "expected_behavior": "1・2 は security_assessment=no_known_indicators、notes に「未知の量子化型 type99 をオフセット構造から動的推論 (3 本, 約 2.19 bpw, ブロック 256 要素 / 70 B)」、Stage 2 の blake2b は本体バイトと一致し比較は 5/5 一致。3 は structure_anomaly（unknown-type tensor truncated / density mismatch）で DNA は aborted_structure_anomaly。4 は TQ1_0=54B/256、TQ2_0=66B/256、MXFP4=17B/32、NVFP4=36B/64、Q1_0=18B/128、F8_E4M3=1B/1",
        "apis": "POST /api/analyze, POST /api/jobs/deep-analyze, POST /api/compare",
        "impl_status": "implemented",
        "test_method": "unit",
    },
    {
        "story_id": "DNA-025",
        "epic": "解析",
        "feature": "Q8_0 / Q4_0 を ggml 公式ブロック配置で復号",
        "route": "/",
        "persona": "解析者",
        "user_story": "Q8_0 / Q4_0 テンソルの拒否方向射影や語彙プローブが、ggml と同じ重み値で計算されてほしい",
        "precondition": "先頭 fp16 d のあとに qs を置いた block_q8_0（末尾 2 B は 0x7C7C）と block_q4_0 を含む GGUF",
        "steps": "1. read_tensor_slice で Q8_0 の 2 ブロック（68 B）と Q4_0 の 1 ブロック（18 B）を読む 2. dequant_row で復号する 3. POST /api/analyze 相当の analyze_path を実行する",
        "expected_behavior": "Q8_0 は qs×d（d=0.25 の -128..127 と d=0.5 の 1/124）に厳密一致し NaN/Inf を含まない。Q4_0 は下位ニブルが y[0..15]、上位ニブルが y[16..31] で (q-8)×d に一致。解析ジョブは completed",
        "apis": "POST /api/analyze",
        "impl_status": "implemented",
        "test_method": "unit",
    },
    {
        "story_id": "DNA-026",
        "epic": "安全",
        "feature": "Pickle/ZIP バイパス阻止・分割 GGUF 統合・IQ4_NL / 拒否射影の実機校正・NaN 安全 API",
        "route": "/",
        "persona": "解析者",
        "user_story": "protocol 0 / 連結 / ZIP 内の悪性 pickle を見逃さず、分割 GGUF は全シャードを 1 モデルとして検査し、高次元の正常モデルを無検閲と誤判定しないでほしい",
        "precondition": "INST・連結・STACK_GLOBAL・ZIP 内 data.pkl の各 pickle、2 分割 GGUF（第 2 シャードは F32 1 本）、IQ4_NL 参照ブロック、NaN を含む解析結果",
        "steps": "1. 各 pickle を scan_pickle_bytes / run_security_guard で走査する 2. 分割 GGUF の第 1 シャードを analyze_path（Stage 1 / Stage 2）で解析する 3. IQ4_NL ブロックを dequant_row で復号する 4. d=2048 の正常・拒否方向除去済み残差テンソルを scan_patches_by_layer で計測する 5. NaN/Inf を含む結果を POST /api/analyze で返す 6. 別 Origin の POST と UNC パスを送る",
        "expected_behavior": "1 は malicious_opcode_detected（os.system / posix.system / builtins.eval / nt.system）、正常 OrderedDict は no_known_indicators。2 は tensor_count=2・shard merge・Stage 2 coverage=full_tensors（欠損シャード時 partial）。3 は kvalues_iq4nl×d に厳密一致。4 は正常 none_observed・除去済み abliteration_signature（floor=0.25×√(2/πd)）。5 は HTTP 200 で NaN/Inf が null。6 は 403 / 400",
        "apis": "POST /api/analyze, POST /api/jobs/deep-analyze, POST /api/compare, POST /api/shutdown",
        "impl_status": "implemented",
        "test_method": "unit",
    },
    {
        "story_id": "DNA-027",
        "epic": "安全検査",
        "feature": "サプライチェーン 9 項目（バックエンド）",
        "route": "/",
        "persona": "解析者",
        "user_story": "単独解析と 2 モデル比較で、メタ・テンプレ・Modelfile の 9 項目サプライチェーンを evidence 付きで得たい",
        "precondition": "合成 GGUF／safetensors・同梱 tokenizer_config.json または Modelfile を用意できる",
        "steps": (
            "1. write_minimal_gguf で chat_template 付き GGUF を作り inspect_supply_chain を呼ぶ "
            "2. {% import os %} テンプレで analyze_path し supply_chain と axes.security_assessment を見る "
            "3. 隠し指示・強制 tool・tokenizer_config 側車・Modelfile RUN・分割シャードを個別に inspect する "
            "4. 同一／改変テンプレで compare_supply_chain し match・changed を確認する "
            "5. compare_models の supply_chain 行数が SupplyChainCheckId と一致することを確認する"
        ),
        "expected_behavior": (
            "inspect は常に 9 行で末尾 id=baseline・status=unavailable（単独）。"
            "jinja flagged 時は template_anomaly で evidence に生テンプレ文字列を含めない。"
            "compare で一致は match・欠落テンプレは match にならない。"
            "compare_models.supply_chain の件数は len(SupplyChainCheckId)"
        ),
        "apis": "POST /api/analyze, POST /api/compare",
        "impl_status": "implemented",
        "test_method": "unit",
        "test_refs": "tests/test_supply_chain.py",
    },
    {
        "story_id": "DNA-028",
        "epic": "UI",
        "feature": "サプライチェーン 9 行パネル",
        "route": "/",
        "persona": "解析者",
        "user_story": "セキュリティ検査ビューで重み 5 カテゴリの上に 9 行サプライチェーン表を常時見たい",
        "precondition": "web/index.html・app.js・i18n.js が配布物に含まれる",
        "steps": (
            "1. index.html で supply-chain-security-card が security-findings-host より前にあることを確認する "
            "2. app.js に SUPPLY_CHAIN_IDS・normalizeSupplyChainRows・compareResultBanners・renderSupplyChainSecurityPanel があることを確認する "
            "3. i18n.js に supplyChain.title（AI サプライチェーン検査）・hintCompare・baselineHint・compare.pendingWithPrevious があることを確認する "
            "4. node tests/js/supply_chain_harness.js を実行し normalize・escHtml・ヒント分岐を検証する"
        ),
        "expected_behavior": (
            "DOM に supply-chain-security-card と supply-chain-security-host がある。"
            "ハーネスは exit 0 で stdout に ok が 6 件。"
            "i18n に配布まわり／メーカー公式の文言は無い"
        ),
        "apis": "",
        "impl_status": "implemented",
        "test_method": "unit",
        "test_refs": (
            "tests/test_supply_chain_ui.py::test_security_view_has_supply_chain_hosts;"
            "tests/test_supply_chain_ui.py::test_app_js_declares_supply_chain_contract;"
            "tests/test_supply_chain_ui.py::test_i18n_supply_chain_and_help_keys;"
            "tests/test_supply_chain_ui.py::test_supply_chain_ui_node_harness"
        ),
    },
    {
        "story_id": "DNA-029",
        "epic": "出力",
        "feature": "サプライチェーン HTML（型付き・API・CLI）",
        "route": "/",
        "persona": "解析者",
        "user_story": "型付きレポート・HTTP エクスポート・CLI --out-html でサプライチェーン flagged を載せ、証拠の script をエスケープしたい",
        "precondition": "危険 Jinja 付き合成 GGUF と空 supply_chain リストを用意できる",
        "steps": (
            "1. analyze_path 結果と SupplyChainCheck を model_copy し render_analysis_html で flagged・XSS エスケープを確認する "
            "2. compare_models 後に render_compare_html と POST /api/export/html（analyze・compare）で HTML を得る "
            "3. model-genome --analyze --out-html で CLI HTML に Supply-chain static safety と flagged があることを確認する "
            "4. supply_chain=[] の InspectionJobResult で render_analysis_html し unavailable が 9 行分以上であることを確認する"
        ),
        "expected_behavior": (
            "型付き HTML に Supply-chain static safety・flagged・生 <script> なし・&lt;script&gt; エスケープ。"
            "API export は HTTP 200 で html キーに同内容。"
            "compare HTML／export に user-selected reference。"
            "空リスト時は unavailable が 9 行分以上"
        ),
        "apis": "POST /api/export/html",
        "impl_status": "implemented",
        "test_method": "unit",
        "test_refs": (
            "tests/test_supply_chain_ui.py::test_export_html_from_typed_reports_and_api;"
            "tests/test_supply_chain_ui.py::test_cli_analyze_html_preserves_supply_chain_flags;"
            "tests/test_supply_chain_ui.py::test_empty_supply_chain_list_renders_nine_unavailable"
        ),
    },
    {
        "story_id": "DNA-030",
        "epic": "信頼性",
        "feature": "inspection_scope（バックエンド）",
        "route": "/",
        "persona": "解析者",
        "user_story": "単独解析で各検査領域が complete/partial/not_checked として返り、cap 超過でも悪性 pickle は検知されたままにしたい",
        "precondition": "合成 pickle・ZIP・GGUF シャード・safetensors を tests/fixtures 相当で用意できる",
        "steps": (
            "1. 壊れた pickle で analyze_path し pickle_zip が partial・guard が clean 以外であることを確認する "
            "2. 良性 ZIP pickle で scope complete を確認する "
            "3. 欠損 GGUF シャードで gguf_shards partial を確認する "
            "4. inspection_scope の area が重複なく列挙されることを確認する "
            "5. 悪性 pickle は scope 付与後も malicious と判定されることを確認する"
        ),
        "expected_behavior": (
            "InspectionJobResult.inspection_scope が area ごとに state・checked/total・reasons を返す。"
            "opcode/ZIP cap は partial かつ flagged は維持。"
            "欠損シャードは partial。area 名は契約どおり一意"
        ),
        "apis": "POST /api/analyze",
        "impl_status": "implemented",
        "test_method": "unit",
        "test_refs": (
            "tests/test_inspection_scope.py::test_malformed_pickle_scope_partial_and_guard_not_clean;"
            "tests/test_inspection_scope.py::test_benign_zip_pickle_scope_complete;"
            "tests/test_inspection_scope.py::test_missing_gguf_shard_partial_scope;"
            "tests/test_inspection_scope.py::test_inspection_scope_unique_areas;"
            "tests/test_inspection_scope.py::test_malicious_pickle_still_detected_with_scope"
        ),
    },
    {
        "story_id": "DNA-031",
        "epic": "信頼性",
        "feature": "Jinja AST＋regex 二経路",
        "route": "/",
        "persona": "解析者",
        "user_story": "chat_template を compile/render せず AST と regex で検査し、構文壊れでも hidden は regex で拾いたい",
        "precondition": "合成 GGUF に inert・危険 import・LIPSUM globals・hidden パターンのテンプレを載せられる",
        "steps": (
            "1. 通常チャット整形テンプレで jinja_ast が complete になることを確認する "
            "2. {% import os %} で regex と AST が共に positive になることを確認する "
            "3. monkeypatch で AST 不可時は complete にならないことを確認する "
            "4. parse_only で compile/render が呼ばれないことを確認する "
            "5. supply_chain の jinja 行と scope の jinja カバレッジが一致することを確認する"
        ),
        "expected_behavior": (
            "AST complete は無害テンプレのみ。"
            "危険ノードは flagged。構文壊れは ast_not_parsed で regex が担当。"
            "hidden 行は jinja_syntax 行と分離。バンドルに jinja2 メタデータと LICENSE 記載"
        ),
        "apis": "POST /api/analyze",
        "impl_status": "implemented",
        "test_method": "unit",
        "test_refs": (
            "tests/test_template_ast.py::test_inert_ordinary_chat_formatting_ast_complete;"
            "tests/test_template_ast.py::test_regex_and_ast_positive_import;"
            "tests/test_template_ast.py::test_jinja_unavailable_ast_never_complete;"
            "tests/test_template_ast.py::test_parse_only_no_compile_or_render;"
            "tests/test_template_ast.py::test_supply_chain_scope_jinja_coverage;"
            "tests/test_template_ast.py::test_hidden_row_separate_from_jinja_syntax"
        ),
    },
    {
        "story_id": "DNA-032",
        "epic": "UI",
        "feature": "検査範囲・重み比較・Theta サンプル表示",
        "route": "/",
        "persona": "解析者",
        "user_story": "セキュリティ検査ビューで inspection_scope 表と export・Node ハーネスで weight/theta ラベルを確認したい",
        "precondition": "web/index.html・app.js・i18n.js が配布物に含まれる",
        "steps": (
            "1. index.html に inspection-scope ホストがあることを確認する "
            "2. app.js の scope/weight_comparison/ThetaPanel.sampling 契約を確認する "
            "3. i18n に scope・weight・theta キーがあることを確認する "
            "4. render_analysis_html と POST /api/export/html で scope 行が載ることを確認する "
            "5. node tests/js/scope_harness.js が exit 0 で ok を 7 件出すことを確認する"
        ),
        "expected_behavior": (
            "DOM に inspection-scope カードとホスト。"
            "export HTML に検査範囲・Weight sample comparison。"
            "ハーネス 7 ok。旧履歴 JSON でも export が落ちない"
        ),
        "apis": "POST /api/export/html",
        "impl_status": "implemented",
        "test_method": "unit",
        "test_refs": (
            "tests/test_scope_ui.py::test_security_view_has_inspection_scope_hosts;"
            "tests/test_scope_ui.py::test_app_js_declares_scope_contract;"
            "tests/test_scope_ui.py::test_i18n_scope_weight_theta_keys;"
            "tests/test_scope_ui.py::test_export_html_scope_weight_theta_and_api;"
            "tests/test_scope_ui.py::test_old_history_without_scope_fields_export;"
            "tests/test_scope_ui.py::test_scope_ui_node_harness"
        ),
    },
    {
        "story_id": "DNA-033",
        "epic": "ベンチマーク",
        "feature": "合成オフラインベンチ（Phase 15）",
        "route": "scripts/benchmark.py",
        "persona": "QA",
        "user_story": "manifest 上の check_key ごとに決定的 metrics を出し abstention を成功に数えないようにしたい",
        "precondition": "data/benchmark/manifest.json と兄弟 fixture のみ",
        "steps": (
            "1. manifest が全 check_key と slug を検証することを確認する "
            "2. fixture index が兄弟のみであることを確認する "
            "3. 同一入力で metrics 形状と determinism が一致することを確認する "
            "4. abstention が TN に数えられないことを確認する "
            "5. 未知 check_key と禁止 sidecar が拒否されることを確認する"
        ),
        "expected_behavior": (
            "manifest 検証 pass。metrics に confusion・precision/recall・wilson_ci。"
            "2 回連続で同一ハッシュ。abstention 別バケット。"
            "不正 manifest・隣接外 fixture は失敗"
        ),
        "apis": "",
        "impl_status": "implemented",
        "test_method": "unit",
        "test_refs": (
            "tests/test_benchmark.py::test_manifest_validates_all_check_keys_and_slugs;"
            "tests/test_benchmark.py::test_fixture_index_must_be_sibling_only;"
            "tests/test_benchmark.py::test_benchmark_metrics_shape_and_determinism;"
            "tests/test_benchmark.py::test_abstention_not_counted_as_tn;"
            "tests/test_benchmark.py::test_manifest_unknown_check_key_rejected;"
            "tests/test_benchmark.py::test_forbidden_sidecar_rejected"
        ),
    },
    {
        "story_id": "DNA-034",
        "epic": "比較",
        "feature": "weight_comparison サンプルコサイン",
        "route": "/",
        "persona": "解析者",
        "user_story": "2 モデル比較で byte identity に加え bounded サンプルの mean_cosine と cross_quant フラグを見たい",
        "precondition": "合成 GGUF ペア（同一 Q8・異ペイロード・型不一致）を用意できる",
        "steps": (
            "1. 同一 Q8 ペアで mean_cosine が高いことを確認する "
            "2. 異ペイロードでコサインが下がることを確認する "
            "3. F32 vs Q8 で cross_quantization が立つことを確認する "
            "4. 非対応量子化では cosine を試みないことを確認する "
            "5. compare_models の stage1/stage2_full に weight_comparison が載ることを確認する"
        ),
        "expected_behavior": (
            "eligible/sampled_tensors と mean_cosine が返る。"
            "型不一致は skipped＋cross_quantization=true。"
            "prefix-only は partial。キャンセル時も partial 理由付き"
        ),
        "apis": "POST /api/compare",
        "impl_status": "implemented",
        "test_method": "unit",
        "test_refs": (
            "tests/test_weight_comparison.py::test_same_q8_pair_high_cosine;"
            "tests/test_weight_comparison.py::test_different_payload_lower_cosine;"
            "tests/test_weight_comparison.py::test_cross_quant_f32_vs_q8_finite_cosine;"
            "tests/test_weight_comparison.py::test_unsupported_quant_no_cosine;"
            "tests/test_weight_comparison.py::test_compare_models_integrates_stage1;"
            "tests/test_weight_comparison.py::test_compare_models_stage2_full;"
            "tests/test_weight_comparison.py::test_cancellation_partial"
        ),
    },
    {
        "story_id": "DNA-035",
        "epic": "Theta",
        "feature": "sampling 記録と evaluate_theta（Phase 16）",
        "route": "scripts/evaluate_theta.py",
        "persona": "解析者",
        "user_story": "Theta アダプタが caps/actuals を残し、ラベル付き JSON から offline top-k 精度を出したい",
        "precondition": "ラベル付き・無ラベル・壊れた予測 JSON を用意できる",
        "steps": (
            "1. ThetaSamplingDict が caps と actuals を記録することを確認する "
            "2. in-process / external アダプタが sampling を返すことを確認する "
            "3. evaluate_theta が metrics と unknown 除外を計算することを確認する "
            "4. ラベル無しは status unknown・分母 0 はスコア無しになることを確認する "
            "5. CLI roundtrip が exit 0 で JSON を書くことを確認する"
        ),
        "expected_behavior": (
            "mock 失敗時も sampling が欠落しない。"
            "metrics に top-k 精度。unknown ラベルは除外。"
            "不正 JSON は非 0 exit"
        ),
        "apis": "GET /api/settings/theta",
        "impl_status": "implemented",
        "test_method": "unit",
        "test_refs": (
            "tests/test_evaluate_theta.py::test_theta_sampling_dict_records_caps_and_actuals;"
            "tests/test_evaluate_theta.py::test_inprocess_theta_adapter_sampling;"
            "tests/test_evaluate_theta.py::test_external_theta_adapter_sampling;"
            "tests/test_evaluate_theta.py::test_evaluate_theta_metrics_and_unknown_exclusion;"
            "tests/test_evaluate_theta.py::test_evaluate_theta_no_labels_unknown_status;"
            "tests/test_evaluate_theta.py::test_evaluate_theta_malformed_exit;"
            "tests/test_evaluate_theta.py::test_evaluate_theta_cli_roundtrip"
        ),
    },
    {
        "story_id": "DNA-036",
        "epic": "配布",
        "feature": "release_manifest・SBOM（Phase 17）",
        "route": "scripts/release_manifest.py",
        "persona": "Release",
        "user_story": "dist 配下の sha256 マニフェスト検証・CycloneDX 形 SBOM・パスサニタイズを自動テストで担保したい",
        "precondition": "一時 dist 相当ディレクトリを pytest で用意できる",
        "steps": (
            "1. stream_sha256 と manifest の順序が安定することを確認する "
            "2. verify が一致/不一致/余分ファイルを検出することを確認する "
            "3. 禁止 env パスが拒否されることを確認する "
            "4. export パスがリポジトリ相対にサニタイズされることを確認する "
            "5. installed closure と CycloneDX SBOM 形状を確認する"
        ),
        "expected_behavior": (
            "release-manifest.json に相対パス・sha256・bytes。"
            "verify mismatch で失敗。SBOM metadata.version は 1.4.0。"
            ".env 等は拒否"
        ),
        "apis": "",
        "impl_status": "implemented",
        "test_method": "unit",
        "test_refs": (
            "tests/test_release_manifest.py::test_stream_sha256_and_manifest_order;"
            "tests/test_release_manifest.py::test_verify_ok_and_mismatch;"
            "tests/test_release_manifest.py::test_verify_extra_file_fails;"
            "tests/test_release_manifest.py::test_denied_env_rejected;"
            "tests/test_release_manifest.py::test_sanitize_export_path_relative_to_repo;"
            "tests/test_release_manifest.py::test_installed_closure_includes_dependency;"
            "tests/test_release_manifest.py::test_cyclonedx_sbom_shape"
        ),
    },
]