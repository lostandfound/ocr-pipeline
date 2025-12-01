"""Tests for utility functions."""

import os
import tempfile
import shutil
from pathlib import Path
import pytest

from ocr_pipeline.utils import copy_file, ensure_directory_exists, find_image_files


class TestCopyFile:
    """Tests for copy_file function."""

    def test_copy_valid_file(self):
        """Given: 有効なファイルのコピー
        When: copy_fileを呼び出す
        Then: ファイルがコピーされる
        """
        # Given
        with tempfile.TemporaryDirectory() as tmpdir:
            source_file = os.path.join(tmpdir, "source.txt")
            dest_file = os.path.join(tmpdir, "dest.txt")
            with open(source_file, "w") as f:
                f.write("test content")
            
            # When
            copy_file(source_file, dest_file)
            
            # Then
            assert os.path.exists(dest_file)
            with open(dest_file, "r") as f:
                assert f.read() == "test content"

    def test_copy_nonexistent_file(self):
        """Given: 存在しないソースファイル
        When: copy_fileを呼び出す
        Then: FileNotFoundErrorが発生する
        """
        # Given
        with tempfile.TemporaryDirectory() as tmpdir:
            nonexistent_file = os.path.join(tmpdir, "nonexistent.txt")
            dest_file = os.path.join(tmpdir, "dest.txt")
            
            # When/Then
            with pytest.raises(FileNotFoundError):
                copy_file(nonexistent_file, dest_file)


class TestEnsureDirectoryExists:
    """Tests for ensure_directory_exists function."""

    def test_ensure_directory_exists_new(self):
        """Given: 存在しないディレクトリ
        When: ensure_directory_existsを呼び出す
        Then: ディレクトリが作成される
        """
        # Given
        with tempfile.TemporaryDirectory() as tmpdir:
            test_path = os.path.join(tmpdir, "new_dir")
            
            # When
            ensure_directory_exists(test_path)
            
            # Then
            assert os.path.isdir(test_path)

    def test_ensure_directory_exists_existing(self):
        """Given: 既存ディレクトリ
        When: ensure_directory_existsを呼び出す
        Then: エラーなし
        """
        # Given
        with tempfile.TemporaryDirectory() as tmpdir:
            test_path = os.path.join(tmpdir, "existing_dir")
            os.makedirs(test_path)
            
            # When
            ensure_directory_exists(test_path)  # Should not raise error
            
            # Then
            assert os.path.isdir(test_path)

    def test_ensure_directory_exists_empty_string(self):
        """Given: 空文字列
        When: ensure_directory_existsを呼び出す
        Then: エラーが発生する
        """
        # Given
        empty_path = ""
        
        # When/Then
        with pytest.raises(OSError):
            ensure_directory_exists(empty_path)


class TestFindImageFiles:
    """Tests for find_image_files function."""

    def test_find_image_files_success(self):
        """Given: 画像ファイルが存在するディレクトリ
        When: find_image_filesを呼び出す
        Then: 画像ファイルがページ番号順にソートされて返される
        """
        # Given
        with tempfile.TemporaryDirectory() as tmpdir:
            from PIL import Image
            img = Image.new('RGB', (100, 100), color='white')
            
            # Create images in non-sequential order
            img.save(os.path.join(tmpdir, "page_003.png"), "PNG")
            img.save(os.path.join(tmpdir, "page_001.png"), "PNG")
            img.save(os.path.join(tmpdir, "page_002.png"), "PNG")
            
            # When
            image_files = find_image_files(tmpdir, "page_*.png")
            
            # Then
            assert len(image_files) == 3
            # Check that files are sorted by page number
            assert "page_001.png" in image_files[0]
            assert "page_002.png" in image_files[1]
            assert "page_003.png" in image_files[2]

    def test_find_image_files_nonexistent_directory(self):
        """Given: 存在しないディレクトリ
        When: find_image_filesを呼び出す
        Then: FileNotFoundErrorが発生する
        """
        # Given
        nonexistent_dir = "/nonexistent/directory"
        
        # When/Then
        with pytest.raises(FileNotFoundError):
            find_image_files(nonexistent_dir)

    def test_find_image_files_no_images(self):
        """Given: 画像ファイルが存在しないディレクトリ
        When: find_image_filesを呼び出す
        Then: ValueErrorが発生する
        """
        # Given
        with tempfile.TemporaryDirectory() as tmpdir:
            # When/Then
            with pytest.raises(ValueError, match="No image files found"):
                find_image_files(tmpdir, "page_*.png")

    def test_find_image_files_not_a_directory(self):
        """Given: ディレクトリではないパス
        When: find_image_filesを呼び出す
        Then: ValueErrorが発生する
        """
        # Given
        with tempfile.NamedTemporaryFile(delete=False) as tmpfile:
            tmpfile_path = tmpfile.name
        
        try:
            # When/Then
            with pytest.raises(ValueError, match="Path is not a directory"):
                find_image_files(tmpfile_path)
        finally:
            os.unlink(tmpfile_path)

