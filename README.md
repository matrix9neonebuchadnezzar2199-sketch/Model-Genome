# LLM-DNA

配布 LLM 重み（GGUF / safetensors / LoRA、`.pt`/`.bin` は pickle 静的検査のみ）を**推論実行せず**に検査するローカルツールです。

- **Tier 1**: 構造・安全性・テンソル指紋・無検閲／語彙パッチ兆候・MoE 静的ジャンル推定
- **Tier 2**: Theta-1B 潜在照合（Gate C2 未充足時は fail-closed）

## 起動

```powershell
cd H:\CURSOR\LLM-DNA
pip install -e ".[dev]"
llm-dna --serve --port 8765
```

ブラウザ: http://127.0.0.1:8765/

開発時のモデル置き場は `H:\CURSOR\LLM-DNA\models\` です。画面の `/models` 一覧はここ（または `LLM_DNA_MODELS_DIR`）を再帰的に読みます。

## 単独 EXE

Python を入れていない PC では、単一実行ファイルと隣の `models` フォルダで動きます。Web UI・基準指紋・版情報は EXE に同梱し、分析する重みだけを外に置きます。

```powershell
cd H:\CURSOR\LLM-DNA
python scripts/build_exe.py
```

成果物:

```text
H:\CURSOR\LLM-DNA\dist\
├── LLM-DNA.exe
└── models\          ← .gguf / .safetensors / .pt / .bin を置く
    └── README.txt
```

引数なし（ダブルクリック）で `http://127.0.0.1:8765/` を開き、8765 が使用中なら 8799 まで空きポートを探します。ブラウザを開かない起動と、EXE からの一発解析:

```powershell
dist\LLM-DNA.exe --serve --port 8765 --no-browser
dist\LLM-DNA.exe --analyze "D:\models\example.gguf"
```

## 使用例

CLI 一発解析:

```powershell
llm-dna --analyze "D:\models\example.gguf"
```

2 モデル静的比較（推論せず、両ファイルの SHA-256 不変を確認）:

```powershell
llm-dna --compare "D:\models\base.gguf" "D:\models\patched.gguf"
```

## 終了

- **ブラウザを閉じただけではプロセスは終了しません。**
- 終了方法: コンソールで `Ctrl+C`。
- ポート使用中と出た場合: 上記で終了してから再起動する。解消しない場合はタスクマネージャで `LLM-DNA.exe`（開発時は `python`）を終了する。

## 検証

```powershell
python TEST.py
pytest
python scripts/run-user-story-tests.py
```

## 安全ポリシー

`pickle.load` / `torch.load(weights_only=False)` / モデル forward / Jinja 評価実行は行いません。解析前後のファイル SHA-256 とサイズ不変を検証します。

## ドキュメント

- 設計索引: [docs/00-index.md](docs/00-index.md)
- ユーザーストーリー: [docs/user-stories/README.md](docs/user-stories/README.md)

## 版

正本: `pyproject.toml` の `[project].version`（UI ヘッダーに常時表示）。