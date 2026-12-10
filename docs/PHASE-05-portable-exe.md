# PHASE 05 — 単独 EXE 化（`/dist` 格納・`/models` 外部配置・全リソース本体同梱）

## 担当
- 実装ワーカー: `grok-4.7-high`
- 管理レビュー: `claude-opus-5-5-high`
- ビルド・実機 EXE 検証: 親統合

## 目的
`LLM-DNA` を Python 環境なしで動作する **単独実行ファイル（`H:\CURSOR\LLM-DNA\dist\LLM-DNA.exe`）** としてビルド可能にする。分析対象モデルのみ EXE 隣の `dist/models/`（開発時は `H:\CURSOR\LLM-DNA\models/`）に外部配置し、Web UI・基準指紋・拒否方向辞書・版情報などその他すべての資産を EXE 本体へ同梱する。

## 構成仕様

```text
H:\CURSOR\LLM-DNA\dist\
├── LLM-DNA.exe          ← 単独 EXE（web/, data/references/, pyproject.toml 同梱）
└── models\              ← 分析するモデル（.gguf / .safetensors / .pt / .bin 等）を配置
    └── README.txt       ← 配置案内（モデル一覧スキャン対象外）
```

## 変更対象ファイル
1. `model_genome/paths.py`（新規）— 凍結 EXE (`sys._MEIPASS` / `sys.executable`) と通常実行の両対応パス解決（`bundle_root`, `app_root`, `models_dir`, `ensure_models_dir`, `web_dir`, `references_dir`, `pyproject_path`）
2. `model_genome/version.py` — `pyproject_path()` を使用（EXE 内同梱 `pyproject.toml` から版番号を読込）
3. `model_genome/scan/dna_diff.py` — `references_dir() / "fingerprints.json"` を使用
4. `model_genome/scan/patch_probes.py` — `references_dir() / "refusal_direction.json"` を使用
5. `model_genome/broker/app.py`:
   - `web_dir()` / `references_dir()` を使用
   - `GET /api/models` を追加（`ensure_models_dir()` 内の `.gguf`, `.safetensors`, `.pt`, `.bin`, `.pth`, `.ckpt` を再帰走査、最大 200 件、パス解決のディレクトリ外逸脱防止）
   - `POST /api/analyze` / `POST /api/compare` で相対パス（例: `models/` 内のファイル名）が渡された場合は `models_dir() / rel` としても解決可能にする（`models_dir` 外への `..` 脱出は拒否、絶対パスは従来どおり許可）
6. `model_genome/cli.py`:
   - 凍結 EXE で引数なし起動（ダブルクリック）したときは自動的に `--serve` モードで起動し、既定ポート（8765、使用中なら 8766–8799 の空きポート）でローカルサーバを立ち上げ、既定ブラウザを開く
   - `--no-browser` フラグを追加（自動起動抑止、テスト・CI 用）
   - `uvicorn.run(app, ...)` と直接アプリオブジェクトを渡す（PyInstaller での文字列インポート失敗を回避）
7. `web/index.html` / `web/styles.css` / `web/app.js`:
   - 上部ツールバーに `/models` ドロップダウン＋再読込ボタン（`↻`）を追加（選択するとパス入力欄に即セット）
   - 「レイヤー差分・比較」画面のモデル A / B にも `/models` 選択ドロップダウンを連携
8. `scripts/launcher.py`（新規）— PyInstaller 専用エントリポイント（絶対 import のみで relative import 事故を防止）
9. `scripts/build_exe.py`（新規）— PyInstaller `--onefile` ビルド＆`dist/models/` 初期化スクリプト（不要な重量パッケージ `torch`/`scipy`/`pytest` 等を `excludes` で除外）
10. `tests/test_portable_models.py`（新規）・`tests/test_dna_lineage.py`・`TEST.py`（`PROBE-11`）・`scripts/user_story_catalog.py`（`DNA-012`）・`pyproject.toml`（`0.5.0`）・`CHANGELOG.md`・`README.md`

## 完了定義（Definition of Done）
1. `python TEST.py`（PROBE-01〜11）、`python -m pytest -q`、`python scripts/run-user-story-tests.py`、`node --check web/app.js` がすべて PASS。
2. `python scripts/build_exe.py` で `H:\CURSOR\LLM-DNA\dist\LLM-DNA.exe` と `H:\CURSOR\LLM-DNA\dist\models\` が生成される。
3. 実機 EXE スモークテスト:
   - `dist\LLM-DNA.exe --version` → `0.5.0`
   - `dist\LLM-DNA.exe --analyze <temp_gguf>` → 正常 JSON（`file_guard.unchanged == true`）
   - `dist\LLM-DNA.exe --serve --port 18765 --no-browser` → `/api/version` (`0.5.0`), `/api/models` (`dist\models` 検出), `/api/fixture/qwen38fn?variant=swift_abl`, `/` (HTML 同梱確認) がすべて HTTP 200 を返し、正常終了できる。
