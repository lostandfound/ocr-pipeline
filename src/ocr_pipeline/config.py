"""Configuration management for OCR pipeline."""

import os
from pathlib import Path
from typing import Optional

try:
    import yaml
except ImportError:
    yaml = None

# Default configuration values
DEFAULT_MODEL = "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit"
DEFAULT_PROMPT = "Extract text from this image and return it as Markdown format."

# Configuration file paths (in order of priority)
CONFIG_FILE_PATHS = [
    Path.home() / ".config" / "ocr-pipeline" / "config.yaml",
    Path.cwd() / "ocr-pipeline.yaml",
    Path.cwd() / ".ocr-pipeline.yaml",
]

# Environment variable names
ENV_MODEL = "OCR_PIPELINE_MODEL"
ENV_PROMPT = "OCR_PIPELINE_PROMPT"


def _load_config_file(config_path: Path) -> Optional[dict]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary, or None if file doesn't exist or YAML is not available
    """
    if not config_path.exists():
        return None
    
    if yaml is None:
        return None
    
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except (yaml.YAMLError, OSError):
        return None


def _get_config_from_files() -> dict:
    """Load configuration from files (in priority order).
    
    Returns:
        Configuration dictionary (may be empty)
    """
    config = {}
    
    for config_path in CONFIG_FILE_PATHS:
        file_config = _load_config_file(config_path)
        if file_config:
            config.update(file_config)
            break  # Use first found config file
    
    return config


def get_default_model() -> str:
    """Get default model name from configuration sources.
    
    Priority order:
    1. Environment variable OCR_PIPELINE_MODEL
    2. Configuration file (model field)
    3. Hard-coded default
    
    Returns:
        Model name string
    """
    # Check environment variable first
    env_model = os.getenv(ENV_MODEL)
    if env_model:
        return env_model
    
    # Check configuration files
    file_config = _get_config_from_files()
    if file_config and "model" in file_config:
        return file_config["model"]
    
    # Fall back to hard-coded default
    return DEFAULT_MODEL


def get_default_prompt() -> str:
    """Get default prompt from configuration sources.
    
    Priority order:
    1. Environment variable OCR_PIPELINE_PROMPT
    2. Configuration file (prompt field)
    3. Hard-coded default
    
    Returns:
        Prompt string
    """
    # Check environment variable first
    env_prompt = os.getenv(ENV_PROMPT)
    if env_prompt:
        return env_prompt
    
    # Check configuration files
    file_config = _get_config_from_files()
    if file_config and "prompt" in file_config:
        return file_config["prompt"]
    
    # Fall back to hard-coded default
    return DEFAULT_PROMPT


def get_config_file_path() -> Optional[Path]:
    """Get the path to the configuration file that would be used.
    
    Returns:
        Path to config file, or None if no config file exists
    """
    for config_path in CONFIG_FILE_PATHS:
        if config_path.exists():
            return config_path
    return None

