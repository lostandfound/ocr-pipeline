"""OCR processing module using Ollama API."""

import os
import base64
from pathlib import Path
from typing import List
import requests

from ocr_pipeline.utils import ensure_directory_exists

# Default configuration constants
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3-vl-8b"
DEFAULT_PROMPT = "Extract text from this image and return it as Markdown format."
DEFAULT_TIMEOUT = 60


def process_image_with_ollama(
    image_path: str,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    prompt: str = DEFAULT_PROMPT,
    timeout: int = DEFAULT_TIMEOUT,
) -> str:
    """Process an image with Ollama API to extract Markdown text.
    
    Args:
        image_path: Path to the image file
        ollama_url: Ollama API URL
        model: Ollama model name
        prompt: Prompt for OCR extraction
        timeout: Request timeout in seconds
        
    Returns:
        Extracted Markdown text
        
    Raises:
        FileNotFoundError: If image file doesn't exist
        requests.RequestException: If API call fails
    """
    image_path_obj = Path(image_path)
    if not image_path_obj.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    # Read image and encode to base64
    with open(image_path_obj, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")
    
    # Call Ollama API
    api_url = f"{ollama_url}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "images": [image_data],
    }
    
    response = requests.post(api_url, json=payload, timeout=timeout)
    response.raise_for_status()
    
    result = response.json()
    return result.get("response", "")


def process_images_to_markdown(
    image_paths: List[str],
    output_dir: str,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    prompt: str = DEFAULT_PROMPT,
    timeout: int = DEFAULT_TIMEOUT,
) -> List[str]:
    """Process multiple images to Markdown files.
    
    Args:
        image_paths: List of image file paths
        output_dir: Directory to save Markdown files
        ollama_url: Ollama API URL
        model: Ollama model name
        prompt: Prompt for OCR extraction
        timeout: Request timeout in seconds
        
    Returns:
        List of generated Markdown file paths
        
    Raises:
        OSError: If file operations fail
        requests.RequestException: If API call fails
    """
    output_dir_obj = Path(output_dir)
    ensure_directory_exists(str(output_dir_obj))
    
    markdown_paths = []
    for i, image_path in enumerate(image_paths, start=1):
        # Process image
        markdown_content = process_image_with_ollama(
            image_path, ollama_url, model=model, prompt=prompt, timeout=timeout
        )
        
        # Save Markdown file
        markdown_filename = f"page_{i:03d}.md"
        markdown_path = output_dir_obj / markdown_filename
        with open(markdown_path, "w", encoding="utf-8") as f:
            f.write(markdown_content)
        markdown_paths.append(str(markdown_path))
    
    return markdown_paths

