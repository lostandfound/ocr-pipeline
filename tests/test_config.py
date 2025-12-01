"""Tests for configuration management."""

import os
import tempfile
import pytest
from pathlib import Path
from unittest.mock import patch

from ocr_pipeline.config import (
    get_default_model,
    get_default_prompt,
    get_config_file_path,
    DEFAULT_MODEL,
    DEFAULT_PROMPT,
)


class TestGetDefaultModel:
    """Tests for get_default_model function."""

    def test_get_default_model_from_env(self):
        """Given: OCR_PIPELINE_MODEL環境変数が設定されている
        When: get_default_modelを呼び出す
        Then: 環境変数の値が返される
        """
        with patch.dict(os.environ, {"OCR_PIPELINE_MODEL": "test-model-from-env"}):
            result = get_default_model()
            assert result == "test-model-from-env"

    def test_get_default_model_from_config_file(self):
        """Given: 設定ファイルにmodelが定義されている
        When: get_default_modelを呼び出す
        Then: 設定ファイルの値が返される
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            config_file = Path(tmpdir) / "ocr-pipeline.yaml"
            config_file.write_text("model: test-model-from-file\n", encoding="utf-8")
            
            with patch("ocr_pipeline.config.CONFIG_FILE_PATHS", [config_file]):
                result = get_default_model()
                assert result == "test-model-from-file"

    def test_get_default_model_fallback(self):
        """Given: 環境変数も設定ファイルもない
        When: get_default_modelを呼び出す
        Then: デフォルト値が返される
        """
        with patch.dict(os.environ, {}, clear=True):
            with patch("ocr_pipeline.config._get_config_from_files", return_value={}):
                result = get_default_model()
                assert result == DEFAULT_MODEL

    def test_get_default_model_env_overrides_file(self):
        """Given: 環境変数と設定ファイルの両方が存在
        When: get_default_modelを呼び出す
        Then: 環境変数の値が優先される
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            config_file = Path(tmpdir) / "ocr-pipeline.yaml"
            config_file.write_text("model: test-model-from-file\n", encoding="utf-8")
            
            with patch.dict(os.environ, {"OCR_PIPELINE_MODEL": "test-model-from-env"}):
                with patch("ocr_pipeline.config.CONFIG_FILE_PATHS", [config_file]):
                    result = get_default_model()
                    assert result == "test-model-from-env"


class TestGetDefaultPrompt:
    """Tests for get_default_prompt function."""

    def test_get_default_prompt_from_env(self):
        """Given: OCR_PIPELINE_PROMPT環境変数が設定されている
        When: get_default_promptを呼び出す
        Then: 環境変数の値が返される
        """
        with patch.dict(os.environ, {"OCR_PIPELINE_PROMPT": "Custom prompt"}):
            result = get_default_prompt()
            assert result == "Custom prompt"

    def test_get_default_prompt_fallback(self):
        """Given: 環境変数も設定ファイルもない
        When: get_default_promptを呼び出す
        Then: デフォルト値が返される
        """
        with patch.dict(os.environ, {}, clear=True):
            with patch("ocr_pipeline.config._get_config_from_files", return_value={}):
                result = get_default_prompt()
                assert result == DEFAULT_PROMPT


class TestConfigFilePaths:
    """Tests for configuration file path resolution."""

    def test_get_config_file_path_none(self):
        """Given: 設定ファイルが存在しない
        When: get_config_file_pathを呼び出す
        Then: Noneが返される
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("ocr_pipeline.config.CONFIG_FILE_PATHS", [Path(tmpdir) / "nonexistent.yaml"]):
                result = get_config_file_path()
                assert result is None

    def test_get_config_file_path_exists(self):
        """Given: 設定ファイルが存在する
        When: get_config_file_pathを呼び出す
        Then: ファイルパスが返される
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            config_file = Path(tmpdir) / "ocr-pipeline.yaml"
            config_file.write_text("model: test\n", encoding="utf-8")
            
            with patch("ocr_pipeline.config.CONFIG_FILE_PATHS", [config_file]):
                result = get_config_file_path()
                assert result == config_file

