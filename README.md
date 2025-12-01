# OCR Pipeline

PDFを連番画像に変換し、Ollamaのqwen3-vl-8bモデルを使用してOCR処理を行い、Markdown形式でテキストを抽出するPython CLIツールです。

## 機能

- PDFの各ページをPNG画像に変換（連番ファイル名: `page_001.png`, `page_002.png`, ...）
- Ollama APIを使用したOCR処理（qwen3-vl-8bモデル、カスタマイズ可能）
- PDF書誌情報の抽出とYAML形式での保存
- 構造化された出力（PDF単位で整理）
- TDD（Test-Driven Development）で実装された高品質なコード
- エラーハンドリングと型安全性を重視した設計

## 出力構造

各PDF処理後、以下の構造で出力されます:

```
output/
  document_name/
    ├── document.pdf          # 元のPDFファイル（コピー）
    ├── metadata.yaml          # 書誌情報（YAML形式）
    ├── images/                # 画像フォルダ
    │   ├── page_001.png
    │   ├── page_002.png
    │   └── ...
    └── markdown/              # マークダウンフォルダ
        ├── page_001.md
        ├── page_002.md
        └── ...
```

## 前提条件

- Python 3.11以上
- [uv](https://github.com/astral-sh/uv) - Pythonパッケージマネージャー
- [poppler](https://poppler.freedesktop.org/) - PDF処理ライブラリ
- [Ollama](https://ollama.ai/) - qwen3-vl-8bモデルがインストールされていること

### popplerのインストール

**macOS:**
```bash
brew install poppler
```

**Ubuntu/Debian:**
```bash
sudo apt-get install poppler-utils
```

**Windows:**
[poppler for Windows](https://github.com/oschwartz10612/poppler-windows/releases/)からダウンロードしてインストール

### Ollamaのセットアップ

```bash
# Ollamaのインストール（https://ollama.ai/）
# qwen3-vl-8bモデルのインストール
ollama pull qwen3-vl-8b
```

## インストール

```bash
# リポジトリのクローン
git clone <repository-url>
cd ocr-pipeline

# 依存関係のインストール
uv sync --dev
```

## 使用方法

### 基本的な使用方法

```bash
uv run ocr-pipeline input.pdf
```

### オプション

- `--output-dir`: 出力ディレクトリを指定（デフォルト: `./output`）
- `--ollama-url`: Ollama API URLを指定（デフォルト: `http://localhost:11434`）

```bash
# カスタム出力ディレクトリを指定
uv run ocr-pipeline input.pdf --output-dir /path/to/output

# カスタムOllama URLを指定
uv run ocr-pipeline input.pdf --ollama-url http://localhost:8080
```

## 開発

### テストの実行

```bash
# すべてのテストを実行
uv run pytest

# 詳細な出力で実行
uv run pytest -v

# 特定のテストファイルを実行
uv run pytest tests/test_utils.py
```

### テストカバレッジ

```bash
uv run pytest --cov=src/ocr_pipeline --cov-report=html
```

## プロジェクト構造

```
ocr-pipeline/
├── src/
│   └── ocr_pipeline/
│       ├── __init__.py
│       ├── cli.py              # CLIエントリーポイント
│       ├── pdf_converter.py    # PDF→画像変換
│       ├── ocr_processor.py    # OCR処理（Ollama API）
│       ├── metadata.py         # メタデータ抽出・YAML生成
│       └── utils.py            # ユーティリティ関数
├── tests/
│   ├── test_cli.py
│   ├── test_pdf_converter.py
│   ├── test_ocr_processor.py
│   ├── test_metadata.py
│   └── test_utils.py
├── pyproject.toml
└── README.md
```

## 依存関係

### 本番依存関係

- `pdf2image>=1.16.0` - PDFから画像への変換（popplerベース）
- `pypdf>=6.4.0` - PDFメタデータ抽出
- `pyyaml>=6.0` - YAMLファイルの生成
- `reportlab>=4.4.5` - テスト用PDF生成
- `requests>=2.31.0` - Ollama API呼び出し

### 開発依存関係

- `pytest>=9.0.1` - テストフレームワーク
- `pytest-mock>=3.15.1` - モック機能

## 実装の特徴

- **TDDアプローチ**: すべての機能がテスト駆動開発で実装されています
- **型安全性**: 型ヒントを使用したコード
- **エラーハンドリング**: 適切な例外処理とエラーメッセージ
- **コード品質**: DRY原則、SOLID原則に準拠
- **Pathオブジェクト**: モダンな`pathlib.Path`を使用
- **設定の外部化**: デフォルト値が定数として定義され、カスタマイズ可能

## テスト

現在、16個のテストがすべてパスしています：

```bash
# すべてのテストを実行
uv run pytest

# 詳細な出力で実行
uv run pytest -v

# カバレッジレポートを生成
uv run pytest --cov=src/ocr_pipeline --cov-report=html
```

## トラブルシューティング

### PDF変換エラー

popplerが正しくインストールされているか確認してください：

```bash
# macOS
brew install poppler

# Ubuntu/Debian
sudo apt-get install poppler-utils
```

### Ollama接続エラー

Ollamaが起動しているか、qwen3-vl-8bモデルがインストールされているか確認してください：

```bash
# Ollamaの起動確認
ollama list

# モデルのインストール
ollama pull qwen3-vl-8b
```

## ライセンス

[ライセンス情報を記載]

## 貢献

[貢献方法を記載]

