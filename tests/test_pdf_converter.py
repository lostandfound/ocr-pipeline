"""Tests for PDF converter."""

import os
import tempfile
import pytest
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter

from ocr_pipeline.pdf_converter import convert_pdf_to_images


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


class TestConvertPdfToImages:
    """Tests for convert_pdf_to_images function."""

    def test_convert_valid_pdf_single_page(self):
        """Given: 有効なPDF（1ページ）
        When: convert_pdf_to_imagesを呼び出す
        Then: 1つの画像ファイルが生成される
        """
        # Given
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "test.pdf")
            output_dir = os.path.join(tmpdir, "images")
            create_test_pdf(pdf_path, num_pages=1)
            
            # When
            image_paths = convert_pdf_to_images(pdf_path, output_dir)
            
            # Then
            assert len(image_paths) == 1
            assert os.path.exists(image_paths[0])
            assert image_paths[0].endswith("page_001.png")

    def test_convert_valid_pdf_multiple_pages(self):
        """Given: 有効なPDF（複数ページ）
        When: convert_pdf_to_imagesを呼び出す
        Then: 複数の画像ファイルが生成される
        """
        # Given
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "test.pdf")
            output_dir = os.path.join(tmpdir, "images")
            create_test_pdf(pdf_path, num_pages=3)
            
            # When
            image_paths = convert_pdf_to_images(pdf_path, output_dir)
            
            # Then
            assert len(image_paths) == 3
            assert all(os.path.exists(path) for path in image_paths)
            assert image_paths[0].endswith("page_001.png")
            assert image_paths[1].endswith("page_002.png")
            assert image_paths[2].endswith("page_003.png")

    def test_convert_nonexistent_pdf(self):
        """Given: 存在しないファイル
        When: convert_pdf_to_imagesを呼び出す
        Then: FileNotFoundErrorが発生する
        """
        # Given
        with tempfile.TemporaryDirectory() as tmpdir:
            nonexistent_pdf = os.path.join(tmpdir, "nonexistent.pdf")
            output_dir = os.path.join(tmpdir, "images")
            
            # When/Then
            with pytest.raises(FileNotFoundError):
                convert_pdf_to_images(nonexistent_pdf, output_dir)
