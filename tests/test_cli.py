"""Tests for CLI."""

import os
import tempfile
import pytest
import sys
from unittest.mock import patch, MagicMock
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from pathlib import Path

from ocr_pipeline.cli import main, parse_args, cmd_convert, cmd_md, cmd_json, cmd_process


def create_test_pdf(filepath: str, num_pages: int = 1) -> None:
    """Create a test PDF file with specified number of pages.
    
    Args:
        filepath: Path to save the PDF file
        num_pages: Number of pages to create
    """
    c = canvas.Canvas(filepath, pagesize=letter)
    for i in range(num_pages):
        c.drawString(100, 750, f"Test Page {i + 1}")
        if i < num_pages - 1:
            c.showPage()
    c.save()


def create_test_image(filepath: str) -> None:
    """Create a test image file.
    
    Args:
        filepath: Path to save the image file
    """
    from PIL import Image
    img = Image.new('RGB', (100, 100), color='white')
    img.save(filepath, "PNG")


class TestParseArgs:
    """Tests for parse_args function."""

    def test_parse_args_convert_subcommand(self):
        """Given: convertサブコマンド
        When: parse_argsを呼び出す
        Then: 引数が正しく解析される
        """
        # Given
        test_args = ["convert", "input.pdf"]
        
        # When
        args = parse_args(test_args)
        
        # Then
        assert args.command == "convert"
        assert args.input_pdf == "input.pdf"
        assert args.output_dir == "./output"

    def test_parse_args_convert_with_output_dir(self):
        """Given: convertサブコマンド + --output-dir
        When: parse_argsを呼び出す
        Then: 指定ディレクトリが設定される
        """
        # Given
        test_args = ["convert", "input.pdf", "--output-dir", "custom_output"]
        
        # When
        args = parse_args(test_args)
        
        # Then
        assert args.command == "convert"
        assert args.input_pdf == "input.pdf"
        assert args.output_dir == "custom_output"

    def test_parse_args_md_subcommand(self):
        """Given: mdサブコマンド
        When: parse_argsを呼び出す
        Then: 引数が正しく解析される
        """
        # Given
        test_args = ["md", "image_dir"]
        
        # When
        args = parse_args(test_args)
        
        # Then
        assert args.command == "md"
        assert args.input_path == "image_dir"
        assert args.pattern == "page_*.png"
        assert args.model == "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit"

    def test_parse_args_md_with_pattern(self):
        """Given: mdサブコマンド + --pattern
        When: parse_argsを呼び出す
        Then: 指定パターンが設定される
        """
        # Given
        test_args = ["md", "image_dir", "--pattern", "*.jpg"]
        
        # When
        args = parse_args(test_args)
        
        # Then
        assert args.command == "md"
        assert args.pattern == "*.jpg"

    def test_parse_args_json_subcommand(self):
        """Given: jsonサブコマンド
        When: parse_argsを呼び出す
        Then: 引数が正しく解析される
        """
        # Given
        test_args = ["json", "image_dir"]
        
        # When
        args = parse_args(test_args)
        
        # Then
        assert args.command == "json"
        assert args.input_path == "image_dir"
        assert args.pattern == "page_*.png"
        assert args.model == "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit"

    def test_parse_args_json_with_pattern(self):
        """Given: jsonサブコマンド + --pattern
        When: parse_argsを呼び出す
        Then: 指定パターンが設定される
        """
        # Given
        test_args = ["json", "image_dir", "--pattern", "*.jpg"]
        
        # When
        args = parse_args(test_args)
        
        # Then
        assert args.command == "json"
        assert args.pattern == "*.jpg"

    def test_parse_args_process_subcommand(self):
        """Given: processサブコマンド
        When: parse_argsを呼び出す
        Then: 引数が正しく解析される
        """
        # Given
        test_args = ["process", "input.pdf"]
        
        # When
        args = parse_args(test_args)
        
        # Then
        assert args.command == "process"
        assert args.input_pdf == "input.pdf"
        assert args.output_dir == "./output"
        assert args.model == "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit"
        assert args.format == "md"  # デフォルトはmd

    def test_parse_args_process_with_format_md(self):
        """Given: processサブコマンド + --format md
        When: parse_argsを呼び出す
        Then: formatがmdに設定される
        """
        # Given
        test_args = ["process", "input.pdf", "--format", "md"]
        
        # When
        args = parse_args(test_args)
        
        # Then
        assert args.command == "process"
        assert args.format == "md"

    def test_parse_args_process_with_format_json(self):
        """Given: processサブコマンド + --format json
        When: parse_argsを呼び出す
        Then: formatがjsonに設定される
        """
        # Given
        test_args = ["process", "input.pdf", "--format", "json"]
        
        # When
        args = parse_args(test_args)
        
        # Then
        assert args.command == "process"
        assert args.format == "json"

    def test_parse_args_backward_compatibility(self):
        """Given: サブコマンドなし（後方互換性）
        When: parse_argsを呼び出す
        Then: processサブコマンドとして扱われる
        """
        # Given
        test_args = ["input.pdf"]
        
        # When
        args = parse_args(test_args)
        
        # Then
        assert args.command == "process"
        assert args.input_pdf == "input.pdf"


class TestCmdConvert:
    """Tests for cmd_convert function."""

    def test_cmd_convert_success(self, tmp_path):
        """Given: 有効なPDFファイル
        When: cmd_convertを実行
        Then: 画像が生成される
        """
        # Given
        pdf_file = tmp_path / "test.pdf"
        create_test_pdf(str(pdf_file), num_pages=2)
        output_dir = tmp_path / "output"
        
        args = MagicMock()
        args.input_pdf = str(pdf_file)
        args.output_dir = str(output_dir)
        
        # When
        cmd_convert(args)
        
        # Then
        images_dir = output_dir / pdf_file.stem / "images"
        assert images_dir.exists()
        image_files = list(images_dir.glob("page_*.png"))
        assert len(image_files) == 2

    def test_cmd_convert_nonexistent_file(self):
        """Given: 存在しないPDFファイル
        When: cmd_convertを実行
        Then: FileNotFoundErrorが発生し、終了コード1で終了
        """
        # Given
        args = MagicMock()
        args.input_pdf = "nonexistent.pdf"
        args.output_dir = "./output"
        
        # When/Then
        with pytest.raises(SystemExit) as exc_info:
            cmd_convert(args)
        assert exc_info.value.code == 1


class TestCmdMd:
    """Tests for cmd_md function."""

    def test_cmd_md_directory_success(self, tmp_path):
        """Given: 有効な画像ディレクトリ
        When: cmd_mdを実行
        Then: マークダウンファイルが生成される
        """
        # Given
        image_dir = tmp_path / "images"
        image_dir.mkdir()
        
        # Create test images
        create_test_image(str(image_dir / "page_001.png"))
        create_test_image(str(image_dir / "page_002.png"))
        
        args = MagicMock()
        args.input_path = str(image_dir)
        args.pattern = "page_*.png"
        args.output = None
        args.output_dir = "./output"
        args.model = "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit"
        
        # Mock MLX API
        with patch('ocr_pipeline.cli.process_images_to_markdown') as mock_process:
            mock_process.return_value = [
                str(tmp_path / "markdown" / "page_001.md"),
                str(tmp_path / "markdown" / "page_002.md")
            ]
            
            # When
            cmd_md(args)
            
            # Then
            mock_process.assert_called_once()
            assert len(mock_process.call_args[0][0]) == 2

    def test_cmd_md_single_file_success(self, tmp_path):
        """Given: 有効な単一画像ファイル
        When: cmd_ocrを実行
        Then: マークダウンファイルが生成される
        """
        # Given
        image_file = tmp_path / "test_image.png"
        create_test_image(str(image_file))
        
        args = MagicMock()
        args.input_path = str(image_file)
        args.pattern = "page_*.png"
        args.output = None
        args.output_dir = "./output"
        args.model = "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit"
        
        # Mock MLX API
        with patch('ocr_pipeline.cli.process_image_with_mlx') as mock_process:
            mock_process.return_value = "# Test Markdown\n\nContent from image."
            
            # When
            cmd_md(args)
            
            # Then
            mock_process.assert_called_once_with(
                str(image_file),
                model_name=args.model
            )
            # Check markdown file was created
            markdown_file = tmp_path / "test_image.md"
            assert markdown_file.exists()
            with open(markdown_file, "r", encoding="utf-8") as f:
                assert f.read() == "# Test Markdown\n\nContent from image."

    def test_cmd_md_nonexistent_directory(self):
        """Given: 存在しない画像ディレクトリ
        When: cmd_mdを実行
        Then: FileNotFoundErrorが発生し、終了コード1で終了
        """
        # Given
        args = MagicMock()
        args.input_path = "nonexistent_dir"
        args.pattern = "page_*.png"
        args.output = None
        args.output_dir = "./output"
        args.model = "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit"
        
        # When/Then
        with pytest.raises(SystemExit) as exc_info:
            cmd_md(args)
        assert exc_info.value.code == 1

    def test_cmd_md_nonexistent_file(self):
        """Given: 存在しない画像ファイル
        When: cmd_mdを実行
        Then: FileNotFoundErrorが発生し、終了コード1で終了
        """
        # Given
        args = MagicMock()
        args.input_path = "nonexistent_file.png"
        args.pattern = "page_*.png"
        args.output = None
        args.output_dir = "./output"
        args.model = "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit"
        
        # When/Then
        with pytest.raises(SystemExit) as exc_info:
            cmd_md(args)
        assert exc_info.value.code == 1

    def test_cmd_md_no_images_found(self, tmp_path):
        """Given: 画像ファイルが存在しないディレクトリ
        When: cmd_mdを実行
        Then: ValueErrorが発生し、終了コード1で終了
        """
        # Given
        image_dir = tmp_path / "images"
        image_dir.mkdir()
        
        args = MagicMock()
        args.input_path = str(image_dir)
        args.pattern = "page_*.png"
        args.output = None
        args.output_dir = "./output"
        args.model = "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit"
        
        # When/Then
        with pytest.raises(SystemExit) as exc_info:
            cmd_md(args)
        assert exc_info.value.code == 1

    def test_cmd_md_single_file_with_custom_output(self, tmp_path):
        """Given: 単一画像ファイルとカスタム出力パス
        When: cmd_mdを実行
        Then: 指定されたパスにマークダウンファイルが生成される
        """
        # Given
        image_file = tmp_path / "test_image.png"
        create_test_image(str(image_file))
        output_file = tmp_path / "custom_output.md"
        
        args = MagicMock()
        args.input_path = str(image_file)
        args.pattern = "page_*.png"
        args.output = str(output_file)
        args.output_dir = "./output"
        args.model = "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit"
        
        # Mock MLX API
        with patch('ocr_pipeline.cli.process_image_with_mlx') as mock_process:
            mock_process.return_value = "# Custom Output\n\nContent."
            
            # When
            cmd_md(args)
            
            # Then
            assert output_file.exists()
            with open(output_file, "r", encoding="utf-8") as f:
                assert f.read() == "# Custom Output\n\nContent."


class TestCmdJson:
    """Tests for cmd_json function."""

    def test_cmd_json_directory_success(self, tmp_path):
        """Given: 有効な画像ディレクトリ
        When: cmd_jsonを実行
        Then: JSONファイルが生成される
        """
        # Given
        image_dir = tmp_path / "images"
        image_dir.mkdir()
        
        # Create test images
        create_test_image(str(image_dir / "page_001.png"))
        create_test_image(str(image_dir / "page_002.png"))
        
        args = MagicMock()
        args.input_path = str(image_dir)
        args.pattern = "page_*.png"
        args.output = None
        args.output_dir = "./output"
        args.model = "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit"
        
        # Mock MLX API
        with patch('ocr_pipeline.cli.process_images_to_json') as mock_process:
            mock_process.return_value = [
                str(tmp_path / "json" / "page_001.json"),
                str(tmp_path / "json" / "page_002.json")
            ]
            
            # When
            cmd_json(args)
            
            # Then
            mock_process.assert_called_once()
            assert len(mock_process.call_args[0][0]) == 2

    def test_cmd_json_single_file_success(self, tmp_path):
        """Given: 有効な単一画像ファイル
        When: cmd_jsonを実行
        Then: JSONファイルが生成される
        """
        # Given
        image_file = tmp_path / "test_image.png"
        create_test_image(str(image_file))
        
        args = MagicMock()
        args.input_path = str(image_file)
        args.pattern = "page_*.png"
        args.output = None
        args.output_dir = "./output"
        args.model = "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit"
        
        # Mock MLX API
        with patch('ocr_pipeline.cli.process_image_to_json') as mock_process:
            mock_process.return_value = str(tmp_path / "test_image.json")
            
            # When
            cmd_json(args)
            
            # Then
            mock_process.assert_called_once()


class TestCmdProcess:
    """Tests for cmd_process function."""

    def test_cmd_process_success_default_format(self, tmp_path):
        """Given: 有効なPDFファイル（デフォルトformat=md）
        When: cmd_processを実行
        Then: 画像とマークダウンが生成される
        """
        # Given
        pdf_file = tmp_path / "test.pdf"
        create_test_pdf(str(pdf_file), num_pages=1)
        output_dir = tmp_path / "output"
        
        args = MagicMock()
        args.input_pdf = str(pdf_file)
        args.output_dir = str(output_dir)
        args.model = "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit"
        args.format = "md"
        
        # Mock OCR processing
        with patch('ocr_pipeline.cli.process_images_to_markdown') as mock_process:
            mock_process.return_value = [
                str(output_dir / pdf_file.stem / "markdown" / "page_001.md")
            ]
            
            # When
            cmd_process(args)
            
            # Then
            images_dir = output_dir / pdf_file.stem / "images"
            assert images_dir.exists()
            image_files = list(images_dir.glob("page_*.png"))
            assert len(image_files) == 1
            mock_process.assert_called_once()

    def test_cmd_process_with_format_json(self, tmp_path):
        """Given: 有効なPDFファイル + --format json
        When: cmd_processを実行
        Then: 画像とJSONが生成される
        """
        # Given
        pdf_file = tmp_path / "test.pdf"
        create_test_pdf(str(pdf_file), num_pages=1)
        output_dir = tmp_path / "output"
        
        args = MagicMock()
        args.input_pdf = str(pdf_file)
        args.output_dir = str(output_dir)
        args.model = "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit"
        args.format = "json"
        
        # Mock OCR processing
        with patch('ocr_pipeline.cli.process_images_to_json') as mock_process:
            mock_process.return_value = [
                str(output_dir / pdf_file.stem / "json" / "page_001.json")
            ]
            
            # When
            cmd_process(args)
            
            # Then
            images_dir = output_dir / pdf_file.stem / "images"
            assert images_dir.exists()
            image_files = list(images_dir.glob("page_*.png"))
            assert len(image_files) == 1
            mock_process.assert_called_once()

    def test_cmd_process_nonexistent_file(self):
        """Given: 存在しないPDFファイル
        When: cmd_processを実行
        Then: FileNotFoundErrorが発生し、終了コード1で終了
        """
        # Given
        args = MagicMock()
        args.input_pdf = "nonexistent.pdf"
        args.output_dir = "./output"
        args.model = "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit"
        args.format = "md"
        
        # When/Then
        with pytest.raises(SystemExit) as exc_info:
            cmd_process(args)
        assert exc_info.value.code == 1
