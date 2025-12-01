"""Tests for OCR processor."""

import os
import tempfile
import pytest
import requests
from unittest.mock import Mock, patch
from PIL import Image

from ocr_pipeline.ocr_processor import process_image_with_ollama, process_images_to_markdown


def create_test_image(filepath: str) -> None:
    """Create a test image file.
    
    Args:
        filepath: Path to save the image file
    """
    img = Image.new("RGB", (100, 100), color="white")
    img.save(filepath, "PNG")


class TestProcessImageWithOllama:
    """Tests for process_image_with_ollama function."""

    @patch("ocr_pipeline.ocr_processor.requests.post")
    def test_process_image_success(self, mock_post):
        """Given: API接続成功、OCR成功
        When: process_image_with_ollamaを呼び出す
        Then: Markdownテキストが返される
        """
        # Given
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "model": "qwen3-vl-8b",
            "response": "# Test Content\n\nExtracted text from image",
        }
        mock_post.return_value = mock_response
        
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = os.path.join(tmpdir, "test.png")
            create_test_image(image_path)
            
            # When
            result = process_image_with_ollama(image_path, "http://localhost:11434")
            
            # Then
            assert result == "# Test Content\n\nExtracted text from image"
            mock_post.assert_called_once()

    @patch("ocr_pipeline.ocr_processor.requests.post")
    def test_process_image_api_connection_failure(self, mock_post):
        """Given: API接続失敗
        When: process_image_with_ollamaを呼び出す
        Then: ConnectionErrorが発生する
        """
        # Given
        mock_post.side_effect = requests.ConnectionError("Connection failed")
        
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = os.path.join(tmpdir, "test.png")
            create_test_image(image_path)
            
            # When/Then
            with pytest.raises(requests.ConnectionError):
                process_image_with_ollama(image_path, "http://localhost:11434")

    def test_process_image_nonexistent_file(self):
        """Given: 存在しない画像ファイル
        When: process_image_with_ollamaを呼び出す
        Then: FileNotFoundErrorが発生する
        """
        # Given
        nonexistent_image = "nonexistent.png"
        
        # When/Then
        with pytest.raises(FileNotFoundError):
            process_image_with_ollama(nonexistent_image)
