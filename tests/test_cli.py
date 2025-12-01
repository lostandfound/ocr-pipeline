"""Tests for CLI."""

import os
import tempfile
import pytest
import sys
from unittest.mock import patch, MagicMock
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter

from ocr_pipeline.cli import main, parse_args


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


class TestParseArgs:
    """Tests for parse_args function."""

    def test_parse_args_with_valid_input(self):
        """Given: 有効な引数
        When: parse_argsを呼び出す
        Then: 引数が正しく解析される
        """
        # Given
        test_args = ["input.pdf"]
        
        # When
        args = parse_args(test_args)
        
        # Then
        assert args.input_pdf == "input.pdf"
        assert args.output_dir == "./output"
        assert args.ollama_url == "http://localhost:11434"

    def test_parse_args_with_output_dir(self):
        """Given: 有効な引数 + --output-dir
        When: parse_argsを呼び出す
        Then: 指定ディレクトリが設定される
        """
        # Given
        test_args = ["input.pdf", "--output-dir", "custom_output"]
        
        # When
        args = parse_args(test_args)
        
        # Then
        assert args.input_pdf == "input.pdf"
        assert args.output_dir == "custom_output"

    def test_parse_args_with_ollama_url(self):
        """Given: 有効な引数 + --ollama-url
        When: parse_argsを呼び出す
        Then: 指定URLが設定される
        """
        # Given
        test_args = ["input.pdf", "--ollama-url", "http://localhost:8080"]
        
        # When
        args = parse_args(test_args)
        
        # Then
        assert args.input_pdf == "input.pdf"
        assert args.ollama_url == "http://localhost:8080"
