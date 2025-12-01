"""Tests for OCR processor."""

import os
import tempfile
import pytest
from unittest.mock import Mock, patch
from PIL import Image

from ocr_pipeline.ocr_processor import (
    process_image_with_mlx,
    process_images_to_markdown,
)


def create_test_image(filepath: str) -> None:
    """Create a test image file.
    
    Args:
        filepath: Path to save the image file
    """
    img = Image.new("RGB", (100, 100), color="white")
    img.save(filepath, "PNG")


class TestProcessImageWithMlx:
    """Tests for process_image_with_mlx function."""

    @patch("mlx_vlm.generate")
    @patch("mlx_vlm.prompt_utils.apply_chat_template")
    @patch("mlx_vlm.utils.load_config")
    @patch("mlx_vlm.load")
    def test_process_image_success(self, mock_load, mock_load_config, mock_apply_chat_template, mock_generate):
        """Given: MLXモデルロード成功、OCR成功
        When: process_image_with_mlxを呼び出す
        Then: Markdownテキストが返される
        """
        # Given
        mock_model = Mock()
        mock_processor = Mock()
        mock_config = Mock()
        mock_result = Mock()
        mock_result.text = "# Test Content\n\nExtracted text from image"
        
        mock_load.return_value = (mock_model, mock_processor)
        mock_load_config.return_value = mock_config
        mock_apply_chat_template.return_value = "Formatted prompt"
        mock_generate.return_value = mock_result
        
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = os.path.join(tmpdir, "test.png")
            create_test_image(image_path)
            
            # When
            result = process_image_with_mlx(image_path)
            
            # Then
            assert result == "# Test Content\n\nExtracted text from image"
            mock_load.assert_called_once()
            mock_load_config.assert_called_once()
            mock_apply_chat_template.assert_called_once()
            mock_generate.assert_called_once()

    def test_process_image_nonexistent_file(self):
        """Given: 存在しない画像ファイル
        When: process_image_with_mlxを呼び出す
        Then: FileNotFoundErrorが発生する
        """
        # Given
        nonexistent_image = "nonexistent.png"
        
        # When/Then
        with pytest.raises(FileNotFoundError):
            process_image_with_mlx(nonexistent_image)

    def test_process_image_missing_dependencies(self):
        """Given: mlxまたはmlx_lmがインストールされていない
        When: process_image_with_mlxを呼び出す
        Then: ImportErrorが発生する
        """
        # Given
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = os.path.join(tmpdir, "test.png")
            create_test_image(image_path)
            
            # When/Then
            with patch.dict("sys.modules", {"mlx_vlm": None}):
                with pytest.raises(ImportError, match="mlx-vlm"):
                    process_image_with_mlx(image_path)


class TestProcessImagesToMarkdown:
    """Tests for process_images_to_markdown function."""

    @patch("ocr_pipeline.ocr_processor.process_image_with_mlx")
    def test_process_images_success(self, mock_process_image):
        """Given: 複数の画像ファイル、処理成功
        When: process_images_to_markdownを呼び出す
        Then: マークダウンファイルが生成される
        """
        # Given
        mock_process_image.return_value = "# Page Content\n\nExtracted text"
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test images
            image1 = os.path.join(tmpdir, "page_001.png")
            image2 = os.path.join(tmpdir, "page_002.png")
            create_test_image(image1)
            create_test_image(image2)
            
            output_dir = os.path.join(tmpdir, "markdown")
            
            # When
            result = process_images_to_markdown(
                [image1, image2],
                output_dir
            )
            
            # Then
            assert len(result) == 2
            assert os.path.exists(result[0])
            assert os.path.exists(result[1])
            assert mock_process_image.call_count == 2

    @patch("ocr_pipeline.ocr_processor.process_image_with_mlx")
    def test_process_images_empty_list(self, mock_process_image):
        """Given: 空の画像リスト
        When: process_images_to_markdownを呼び出す
        Then: 空のリストが返される
        """
        # Given
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = os.path.join(tmpdir, "markdown")
            
            # When
            result = process_images_to_markdown([], output_dir)
            
            # Then
            assert result == []
            mock_process_image.assert_not_called()
