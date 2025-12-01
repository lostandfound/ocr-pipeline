# OCR Pipeline

PDFを連番画像に変換し、MLXモデル（`lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit`）を使用してOCR処理を行い、Markdown形式でテキストを抽出するPython CLIツールです。

## 機能

- PDFの各ページをPNG画像に変換（連番ファイル名: `page_001.png`, `page_002.png`, ...）
- MLXモデルを使用したOCR処理（Apple Silicon最適化）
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
    ├── markdown/              # マークダウンフォルダ（--format md時）
    │   ├── page_001.md
    │   ├── page_002.md
    │   └── ...
    └── json/                  # JSONフォルダ（--format json時）
        ├── page_001.json
        ├── page_002.json
        └── ...
```

## 前提条件

- Python 3.11以上
- [uv](https://github.com/astral-sh/uv) - Pythonパッケージマネージャー
- [poppler](https://poppler.freedesktop.org/) - PDF処理ライブラリ
- **Apple Silicon (M1/M2/M3) Mac** - MLXはApple Silicon専用です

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

### MLXモデルのセットアップ

MLXモデルは初回実行時に自動的にダウンロードされます。

- デフォルトモデル: `lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit`
- モデルは`~/.cache/huggingface/hub/`に保存されます
- 初回実行時はモデルのダウンロードに時間がかかる場合があります

### 設定ファイルと環境変数

モデル名をハードコーディングせずに設定する方法が3つあります（優先順位順）：

   1. **コマンドライン引数**（最優先）
   ```bash
   uv run ocr-pipeline md image.png --model "your-model-name"
   ```

2. **環境変数**
   ```bash
   export OCR_PIPELINE_MODEL="your-model-name"
   export OCR_PIPELINE_PROMPT="Custom prompt text"
   uv run ocr-pipeline md image.png
   ```

3. **設定ファイル**
   
   以下のいずれかの場所に`ocr-pipeline.yaml`を作成：
   - `~/.config/ocr-pipeline/config.yaml`（ユーザー全体）
   - `./ocr-pipeline.yaml`（プロジェクト全体）
   - `./.ocr-pipeline.yaml`（プロジェクト全体、隠しファイル）
   
   設定ファイルの例：
   ```yaml
   model: "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit"
   prompt: "Extract text from this image and return it as Markdown format."
   ```
   
   サンプルファイルは`ocr-pipeline.yaml.example`を参照してください。

4. **デフォルト値**（フォールバック）
   - 上記のいずれも設定されていない場合、ハードコーディングされたデフォルト値が使用されます

## インストール

```bash
# リポジトリのクローン
git clone <repository-url>
cd ocr-pipeline

# 依存関係のインストール
uv sync --dev
```

## 使用方法

このツールはサブコマンド形式で、画像化とOCR処理を独立して実行できます。

### サブコマンド

#### 1. `convert` - PDFを画像に変換（画像化のみ）

```bash
# 基本的な使用方法
uv run ocr-pipeline convert input.pdf

# カスタム出力ディレクトリを指定
uv run ocr-pipeline convert input.pdf --output-dir /path/to/output
```

このコマンドは以下を実行します：
- PDFファイルのコピー
- メタデータの抽出とYAML保存
- PDFの各ページをPNG画像に変換

#### 2. `md` - 画像をマークダウンに変換（マークダウン化のみ）

このコマンドは画像ディレクトリまたは単一画像ファイルの両方をサポートします。

**画像ディレクトリの場合：**

```bash
# 基本的な使用方法（画像ディレクトリを指定）
uv run ocr-pipeline md /path/to/images

# カスタムパターンで画像を検出
uv run ocr-pipeline md /path/to/images --pattern "*.jpg"

# カスタム出力ディレクトリを指定
uv run ocr-pipeline md /path/to/images --output /path/to/markdown
```

**単一画像ファイルの場合：**

```bash
# 基本的な使用方法（単一画像ファイルを指定）
uv run ocr-pipeline md /path/to/image.png

# カスタム出力ファイルパスを指定
uv run ocr-pipeline md /path/to/image.png --output /path/to/output.md

# カスタム出力ディレクトリを指定（ファイル名は自動生成）
uv run ocr-pipeline md /path/to/image.png --output /path/to/output_dir

# カスタムMLXモデルを使用
uv run ocr-pipeline md /path/to/image.png --model "your-model-name"
```

このコマンドは以下を実行します：
- **ディレクトリ指定時**: 指定されたディレクトリから画像ファイルを自動検出（デフォルト: `page_*.png`）、各画像をOCR処理してMarkdownファイルを生成
- **単一ファイル指定時**: 指定された画像ファイルをOCR処理してMarkdownファイルを生成（デフォルト: 画像ファイルと同じディレクトリに`<画像ファイル名>.md`として保存）

#### 3. `json` - 画像をJSONに変換（JSON化のみ）

このコマンドは画像ディレクトリまたは単一画像ファイルの両方をサポートします。ezrag page形式のJSONを生成します。

**画像ディレクトリの場合：**

```bash
# 基本的な使用方法（画像ディレクトリを指定）
uv run ocr-pipeline json /path/to/images

# カスタムパターンで画像を検出
uv run ocr-pipeline json /path/to/images --pattern "*.jpg"

# カスタム出力ディレクトリを指定
uv run ocr-pipeline json /path/to/images --output /path/to/json
```

**単一画像ファイルの場合：**

```bash
# 基本的な使用方法（単一画像ファイルを指定）
uv run ocr-pipeline json /path/to/image.png

# カスタム出力ファイルパスを指定
uv run ocr-pipeline json /path/to/image.png --output /path/to/output.json

# カスタム出力ディレクトリを指定（ファイル名は自動生成）
uv run ocr-pipeline json /path/to/image.png --output /path/to/output_dir

# カスタムMLXモデルを使用
uv run ocr-pipeline json /path/to/image.png --model "your-model-name"
```

このコマンドは以下を実行します：
- **ディレクトリ指定時**: 指定されたディレクトリから画像ファイルを自動検出（デフォルト: `page_*.png`）、各画像をOCR処理してJSONファイルを生成
- **単一ファイル指定時**: 指定された画像ファイルをOCR処理してJSONファイルを生成（デフォルト: 画像ファイルと同じディレクトリに`<画像ファイル名>.json`として保存）

#### 4. `process` - 完全なパイプライン（画像化 + OCR）

```bash
# 基本的な使用方法（後方互換性のため、サブコマンドなしでも動作）
uv run ocr-pipeline input.pdf

# または明示的にprocessサブコマンドを指定
uv run ocr-pipeline process input.pdf

# マークダウン形式で出力（デフォルト）
uv run ocr-pipeline process input.pdf --format md

# JSON形式で出力
uv run ocr-pipeline process input.pdf --format json

# カスタム出力ディレクトリとモデルを指定
uv run ocr-pipeline process input.pdf --output-dir /path/to/output --model "your-model-name"
```

このコマンドは以下を実行します：
- `convert`コマンドのすべての処理
- `md`または`json`コマンドのすべての処理（`--format`オプションで指定）

### 共通オプション

すべてのサブコマンドで使用可能：

- `--output-dir`: 出力ディレクトリを指定（デフォルト: `./output`）
- `--model`: MLXモデル名を指定（デフォルト: `lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit`）

### md/jsonサブコマンド専用オプション

- `--pattern`: 画像ファイルの検出パターン（ディレクトリ指定時のみ、デフォルト: `page_*.png`）
- `--output`: 出力ファイルパス（単一画像時）または出力ディレクトリ（ディレクトリ指定時）。デフォルト: 入力と同じディレクトリ

### processサブコマンド専用オプション

- `--format`: 出力形式を指定（`md`または`json`、デフォルト: `md`）

### 使用例

```bash
# 例1: PDFを画像に変換するだけ
uv run ocr-pipeline convert document.pdf

# 例2: 既存の画像ディレクトリからマークダウンを生成
uv run ocr-pipeline md output/document/images

# 例2b: 単一画像ファイルからマークダウンを生成
uv run ocr-pipeline md image.png

# 例2c: 既存の画像ディレクトリからJSONを生成
uv run ocr-pipeline json output/document/images

# 例2d: カスタムMLXモデルを使用
uv run ocr-pipeline md image.png --model "mlx-community/Qwen2.5-VL-2B-Instruct"

# 例3: 完全なパイプライン（画像化 + マークダウン化）
uv run ocr-pipeline process document.pdf

# 例3b: 完全なパイプライン（画像化 + JSON化）
uv run ocr-pipeline process document.pdf --format json

# 例4: 後方互換性（サブコマンドなしでも動作）
uv run ocr-pipeline document.pdf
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
│       ├── config.py            # 設定管理
│       ├── pdf_converter.py     # PDF→画像変換
│       ├── ocr_processor.py    # OCR処理（MLXモデル）
│       ├── metadata.py          # メタデータ抽出・YAML生成
│       └── utils.py             # ユーティリティ関数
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
- `mlx>=0.19.0` - MLXコアライブラリ（Apple Silicon最適化）
- `mlx-vlm>=0.1.0` - MLX Vision Language Modelライブラリ
- `Pillow>=10.0.0` - 画像処理
- `numpy>=1.24.0` - 数値計算
- `torchvision>=0.15.0` - 画像変換処理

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
- **Apple Silicon最適化**: MLXを使用してApple Silicon Macで高速に動作

## テスト

現在、すべてのテストがパスしています：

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

### MLXモデルのエラー

**モデルのダウンロードに失敗する場合:**

- インターネット接続を確認してください
- 初回実行時はモデルが自動ダウンロードされます（数GBのサイズになる場合があります）
- モデルは`~/.cache/huggingface/hub/`に保存されます

**Apple Silicon以外のマシンで実行しようとした場合:**

MLXはApple Silicon (M1/M2/M3) Mac専用です。Intel MacやLinux/Windowsでは動作しません。

**モデルが見つからないエラー:**

指定したモデル名が正しいか確認してください。利用可能なMLXモデルは[Hugging Face](https://huggingface.co/models?library=mlx)で確認できます。

### メモリ不足エラー

大きな画像を処理する際にメモリ不足が発生する場合：

- 画像のサイズを縮小してから処理してください
- より小さなモデル（例: `mlx-community/Qwen2.5-VL-2B-Instruct`）を使用してください

## ライセンス

[ライセンス情報を記載]

## 貢献

[貢献方法を記載]
