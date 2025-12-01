"""Tests for OCR processor."""

import os
import tempfile
import pytest
from unittest.mock import Mock, patch
from PIL import Image

from ocr_pipeline.ocr_processor import (
    process_image_with_mlx,
    process_images_to_markdown,
    create_page_json,
    process_images_to_json,
    process_image_to_json,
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
    @patch("ocr_pipeline.ocr_processor._get_cached_model")
    def test_process_image_success(self, mock_get_cached_model, mock_apply_chat_template, mock_generate):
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
    
        mock_get_cached_model.return_value = (mock_model, mock_processor, mock_config)
        mock_apply_chat_template.return_value = "Formatted prompt"
        mock_generate.return_value = mock_result
    
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = os.path.join(tmpdir, "test.png")
            create_test_image(image_path)
    
            # When
            result = process_image_with_mlx(image_path)
    
            # Then
            assert result == "# Test Content\n\nExtracted text from image"
            mock_get_cached_model.assert_called_once()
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


class TestCreatePageJson:
    """Tests for create_page_json function."""

    def test_create_page_json_minimal_params(self):
        """Given: 最小限の必須パラメータ（page_number, markdown）
        When: create_page_jsonを呼び出す
        Then: 正しいJSON構造が返され、デフォルト値が設定される
        """
        # Given
        page_number = 1
        markdown = "Test content"
        
        # When
        result = create_page_json(page_number, markdown)
        
        # Then
        assert result["page"] == 1
        assert result["markdown"] == "Test content"
        assert result["displayPageNumber"] == ""
        assert result["isSpread"] is False
        assert result["isToc"] is False
        assert result["isIndex"] is False
        assert result["isAppendix"] is False
        assert result["isCover"] is False
        assert result["isAd"] is False

    def test_create_page_json_with_display_page_number(self):
        """Given: displayPageNumberを指定
        When: create_page_jsonを呼び出す
        Then: displayPageNumberが正しく設定される
        """
        # Given
        page_number = 1
        markdown = "Test content"
        display_page_number = "5"
        
        # When
        result = create_page_json(page_number, markdown, display_page_number=display_page_number)
        
        # Then
        assert result["displayPageNumber"] == "5"

    def test_create_page_json_display_page_number_none(self):
        """Given: displayPageNumberがNone
        When: create_page_jsonを呼び出す
        Then: displayPageNumberが空文字列になる
        """
        # Given
        page_number = 1
        markdown = "Test content"
        
        # When
        result = create_page_json(page_number, markdown, display_page_number=None)
        
        # Then
        assert result["displayPageNumber"] == ""

    def test_create_page_json_with_is_toc(self):
        """Given: isTocをTrueに設定
        When: create_page_jsonを呼び出す
        Then: isTocがTrueになる
        """
        # Given
        page_number = 1
        markdown = "Test content"
        
        # When
        result = create_page_json(page_number, markdown, is_toc=True)
        
        # Then
        assert result["isToc"] is True

    def test_create_page_json_all_params(self):
        """Given: すべてのパラメータを指定
        When: create_page_jsonを呼び出す
        Then: すべてのフィールドが正しく設定される
        """
        # Given
        page_number = 5
        markdown = "Full content"
        display_page_number = "10"
        
        # When
        result = create_page_json(
            page_number=page_number,
            markdown=markdown,
            display_page_number=display_page_number,
            is_spread=True,
            is_toc=True,
            is_index=True,
            is_appendix=True,
            is_cover=True,
            is_ad=True,
        )
        
        # Then
        assert result["page"] == 5
        assert result["markdown"] == "Full content"
        assert result["displayPageNumber"] == "10"
        assert result["isSpread"] is True
        assert result["isToc"] is True
        assert result["isIndex"] is True
        assert result["isAppendix"] is True
        assert result["isCover"] is True
        assert result["isAd"] is True


class TestProcessImagesToJson:
    """Tests for process_images_to_json function."""

    @patch("ocr_pipeline.ocr_processor.process_image_with_mlx")
    def test_process_images_to_json_success(self, mock_process_image):
        """Given: 複数の画像ファイル、処理成功
        When: process_images_to_jsonを呼び出す
        Then: JSONファイルが生成され、正しい構造を持つ
        """
        # Given
        mock_process_image.return_value = "# Page Content\n\nExtracted text"
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test images
            image1 = os.path.join(tmpdir, "page_001.png")
            image2 = os.path.join(tmpdir, "page_002.png")
            create_test_image(image1)
            create_test_image(image2)
            
            output_dir = os.path.join(tmpdir, "json")
            
            # When
            result = process_images_to_json(
                [image1, image2],
                output_dir
            )
            
            # Then
            assert len(result) == 2
            assert os.path.exists(result[0])
            assert os.path.exists(result[1])
            assert mock_process_image.call_count == 2
            
            # Verify JSON structure
            import json
            with open(result[0], "r", encoding="utf-8") as f:
                json_data = json.load(f)
                assert json_data["page"] == 1
                assert json_data["markdown"] == "# Page Content\n\nExtracted text"
                assert json_data["displayPageNumber"] == ""
                assert json_data["isToc"] is False

    @patch("ocr_pipeline.ocr_processor.process_image_with_mlx")
    def test_process_images_to_json_empty_list(self, mock_process_image):
        """Given: 空の画像リスト
        When: process_images_to_jsonを呼び出す
        Then: 空のリストが返される
        """
        # Given
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = os.path.join(tmpdir, "json")
            
            # When
            result = process_images_to_json([], output_dir)
            
            # Then
            assert result == []
            mock_process_image.assert_not_called()


class TestProcessImageToJson:
    """Tests for process_image_to_json function."""

    @patch("ocr_pipeline.ocr_processor.process_image_with_mlx")
    def test_process_image_to_json_success(self, mock_process_image):
        """Given: 単一の画像ファイル、処理成功
        When: process_image_to_jsonを呼び出す
        Then: JSONファイルが生成され、正しい構造を持つ
        """
        # Given
        mock_process_image.return_value = "# Page Content\n\nExtracted text"
        
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = os.path.join(tmpdir, "page_001.png")
            create_test_image(image_path)
            output_path = os.path.join(tmpdir, "output.json")
            
            # When
            result = process_image_to_json(
                image_path,
                output_path,
                page_number=1
            )
            
            # Then
            assert result == output_path
            assert os.path.exists(output_path)
            mock_process_image.assert_called_once()
            
            # Verify JSON structure
            import json
            with open(output_path, "r", encoding="utf-8") as f:
                json_data = json.load(f)
                assert json_data["page"] == 1
                assert json_data["markdown"] == "# Page Content\n\nExtracted text"
                assert json_data["displayPageNumber"] == ""
                assert json_data["isToc"] is False

    @patch("ocr_pipeline.ocr_processor.process_image_with_mlx")
    def test_process_image_to_json_with_page_number(self, mock_process_image):
        """Given: page_numberを指定
        When: process_image_to_jsonを呼び出す
        Then: 指定されたpage_numberが設定される
        """
        # Given
        mock_process_image.return_value = "Content"
        
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = os.path.join(tmpdir, "test.png")
            create_test_image(image_path)
            output_path = os.path.join(tmpdir, "output.json")
            
            # When
            result = process_image_to_json(
                image_path,
                output_path,
                page_number=5
            )
            
            # Then
            import json
            with open(output_path, "r", encoding="utf-8") as f:
                json_data = json.load(f)
                assert json_data["page"] == 5
