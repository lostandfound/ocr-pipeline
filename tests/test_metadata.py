"""Tests for metadata extraction."""

import os
import tempfile
import pytest
import yaml
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter

from ocr_pipeline.metadata import extract_metadata, save_metadata_to_yaml


def create_test_pdf_with_metadata(filepath: str, title: str = None, author: str = None) -> None:
    """Create a test PDF file with metadata.
    
    Args:
        filepath: Path to save the PDF file
        title: PDF title
        author: PDF author
    """
    c = canvas.Canvas(filepath, pagesize=letter)
    if title:
        c.setTitle(title)
    if author:
        c.setAuthor(author)
    c.drawString(100, 750, "Test Page")
    c.save()


class TestExtractMetadata:
    """Tests for extract_metadata function."""

    def test_extract_metadata_with_title_and_author(self):
        """Given: 書誌情報ありのPDF
        When: extract_metadataを呼び出す
        Then: メタデータが抽出される
        """
        # Given
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "test.pdf")
            create_test_pdf_with_metadata(pdf_path, title="Test Title", author="Test Author")
            
            # When
            metadata = extract_metadata(pdf_path)
            
            # Then
            assert "title" in metadata
            assert "author" in metadata
            assert "page_count" in metadata
            assert "source_file" in metadata
            assert metadata["source_file"] == "test.pdf"


class TestSaveMetadataToYaml:
    """Tests for save_metadata_to_yaml function."""

    def test_save_metadata_to_yaml(self):
        """Given: 有効なメタデータの保存
        When: save_metadata_to_yamlを呼び出す
        Then: YAMLファイルが生成される
        """
        # Given
        with tempfile.TemporaryDirectory() as tmpdir:
            metadata = {
                "title": "Test Title",
                "author": "Test Author",
                "page_count": 1,
                "source_file": "test.pdf",
                "processed_at": "2024-01-01T00:00:00",
            }
            output_path = os.path.join(tmpdir, "metadata.yaml")
            
            # When
            save_metadata_to_yaml(metadata, output_path)
            
            # Then
            assert os.path.exists(output_path)
            with open(output_path, "r", encoding="utf-8") as f:
                loaded_metadata = yaml.safe_load(f)
                assert loaded_metadata["title"] == "Test Title"
                assert loaded_metadata["author"] == "Test Author"
                assert loaded_metadata["page_count"] == 1
