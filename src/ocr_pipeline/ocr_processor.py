"""OCR processing module using MLX vision language models."""

import json
import sys
from pathlib import Path
from typing import List, Tuple, Dict, Any

from ocr_pipeline.utils import ensure_directory_exists, extract_page_number
from ocr_pipeline.config import get_default_model, get_default_prompt

# Default configuration constants
# Note: These are functions that will be called at runtime, not module-level constants
# For backward compatibility, we keep the constant names but they reference the config system
def _get_default_model() -> str:
    """Get default model name from configuration."""
    return get_default_model()

def _get_default_prompt() -> str:
    """Get default prompt from configuration."""
    return get_default_prompt()

# For backward compatibility, provide constants that call the config functions
DEFAULT_MODEL = _get_default_model()
DEFAULT_PROMPT = _get_default_prompt()

# Model cache to avoid reloading models for multiple images
_model_cache: Dict[str, Tuple[Any, Any, Any]] = {}


def _get_cached_model(model_name: str) -> Tuple[Any, Any, Any]:
    """Get or load model with caching.
    
    Args:
        model_name: MLX model name
        
    Returns:
        Tuple of (model, processor, config)
        
    Raises:
        ImportError: If mlx_vlm is not installed
        RuntimeError: If model loading fails
    """
    if model_name not in _model_cache:
        try:
            from mlx_vlm import load
            from mlx_vlm.utils import load_config
        except ImportError as e:
            raise ImportError(
                "mlx-vlm is required for MLX vision model usage. "
                "Install it with: uv add mlx-vlm"
            ) from e
        
        try:
            model, processor = load(model_name)
            config = load_config(model_name)
            _model_cache[model_name] = (model, processor, config)
        except Exception as e:
            raise RuntimeError(f"Failed to load MLX model '{model_name}': {e}") from e
    
    return _model_cache[model_name]


def clear_model_cache(model_name: str = None) -> None:
    """Clear model cache.
    
    Args:
        model_name: Specific model to clear from cache, or None to clear all
    """
    if model_name is None:
        _model_cache.clear()
    elif model_name in _model_cache:
        del _model_cache[model_name]


def process_image_with_mlx(
    image_path: str,
    model_name: str = DEFAULT_MODEL,
    prompt: str = DEFAULT_PROMPT,
) -> str:
    """Process an image with MLX vision language model to extract Markdown text.
    
    Args:
        image_path: Path to the image file
        model_name: MLX model name (default: lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit)
        prompt: Prompt for OCR extraction
        
    Returns:
        Extracted Markdown text
        
    Raises:
        FileNotFoundError: If image file doesn't exist
        ImportError: If mlx_vlm is not installed
        RuntimeError: If model processing fails
    """
    image_path_obj = Path(image_path)
    if not image_path_obj.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    try:
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template
    except ImportError as e:
        raise ImportError(
            "mlx-vlm is required for MLX vision model usage. "
            "Install it with: uv add mlx-vlm"
        ) from e
    
    try:
        # Get cached or load model and processor
        model, processor, config = _get_cached_model(model_name)
        
        # Prepare image path
        image = [str(image_path_obj)]
        
        # Apply chat template to format the prompt
        formatted_prompt = apply_chat_template(
            processor, config, prompt, num_images=len(image)
        )
        
        # Generate response using mlx_vlm.generate
        result = generate(
            model=model,
            processor=processor,
            prompt=formatted_prompt,
            image=image,
            max_tokens=2048,
            temperature=0.0,  # Deterministic output for OCR
        )
        
        # Extract text from GenerationResult
        # GenerationResult has a 'text' attribute
        return result.text
        
    except (FileNotFoundError, ImportError):
        raise  # Re-raise as-is
    except (ValueError, TypeError) as e:
        raise RuntimeError(f"Invalid input for MLX processing: {e}") from e
    except Exception as e:
        raise RuntimeError(f"Failed to process image with MLX: {e}") from e


def process_images_to_markdown(
    image_paths: List[str],
    output_dir: str,
    model_name: str = DEFAULT_MODEL,
    prompt: str = DEFAULT_PROMPT,
) -> List[str]:
    """Process multiple images to Markdown files using MLX vision language model.
    
    Args:
        image_paths: List of image file paths
        output_dir: Directory to save Markdown files
        model_name: MLX model name
        prompt: Prompt for OCR extraction
        
    Returns:
        List of generated Markdown file paths
        
    Raises:
        OSError: If file operations fail
        RuntimeError: If model processing fails
    """
    output_dir_obj = Path(output_dir)
    ensure_directory_exists(str(output_dir_obj))
    
    markdown_paths = []
    total = len(image_paths)
    for i, image_path in enumerate(image_paths, start=1):
        # Process image with progress indication
        print(f"Processing page {i}/{total}...", file=sys.stderr)
        
        markdown_content = process_image_with_mlx(
            image_path, model_name=model_name, prompt=prompt
        )
        
        # Save Markdown file
        markdown_filename = f"page_{i:03d}.md"
        markdown_path = output_dir_obj / markdown_filename
        with open(markdown_path, "w", encoding="utf-8") as f:
            f.write(markdown_content)
        markdown_paths.append(str(markdown_path))
        print(f"Completed page {i}/{total}", file=sys.stderr)
    
    return markdown_paths


def create_page_json(
    page_number: int,
    markdown: str,
    display_page_number: str = None,
    is_spread: bool = False,
    is_toc: bool = False,
    is_index: bool = False,
    is_appendix: bool = False,
    is_cover: bool = False,
    is_ad: bool = False,
) -> dict:
    """Create a page JSON object in ezrag format.
    
    Args:
        page_number: Page number (1-indexed)
        markdown: Extracted markdown content
        display_page_number: Display page number (default: "" if None)
        is_spread: Whether this is a spread page
        is_toc: Whether this is table of contents
        is_index: Whether this is index
        is_appendix: Whether this is appendix
        is_cover: Whether this is cover page
        is_ad: Whether this is advertisement
        
    Returns:
        Dictionary representing a page object
    """
    return {
        "page": page_number,
        "displayPageNumber": display_page_number if display_page_number is not None else "",
        "isSpread": is_spread,
        "isToc": is_toc,
        "isIndex": is_index,
        "isAppendix": is_appendix,
        "isCover": is_cover,
        "isAd": is_ad,
        "markdown": markdown,
    }


def process_images_to_json(
    image_paths: List[str],
    output_dir: str,
    model_name: str = DEFAULT_MODEL,
    prompt: str = DEFAULT_PROMPT,
) -> List[str]:
    """Process multiple images to JSON files using MLX vision language model.
    
    Each image produces one JSON file with the page object structure.
    
    Args:
        image_paths: List of image file paths
        output_dir: Directory to save JSON files
        model_name: MLX model name
        prompt: Prompt for OCR extraction
        
    Returns:
        List of generated JSON file paths
        
    Raises:
        OSError: If file operations fail
        RuntimeError: If model processing fails
    """
    output_dir_obj = Path(output_dir)
    ensure_directory_exists(str(output_dir_obj))
    
    json_paths = []
    total = len(image_paths)
    for i, image_path in enumerate(image_paths, start=1):
        # Process image with progress indication
        print(f"Processing page {i}/{total}...", file=sys.stderr)
        
        markdown_content = process_image_with_mlx(
            image_path, model_name=model_name, prompt=prompt
        )
        
        # Create page JSON object
        page_obj = create_page_json(
            page_number=i,
            markdown=markdown_content,
        )
        
        # Save JSON file
        json_filename = f"page_{i:03d}.json"
        json_path = output_dir_obj / json_filename
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(page_obj, f, ensure_ascii=False, indent=2)
        json_paths.append(str(json_path))
        print(f"Completed page {i}/{total}", file=sys.stderr)
    
    return json_paths


def process_image_to_json(
    image_path: str,
    output_path: str,
    page_number: int = 1,
    model_name: str = DEFAULT_MODEL,
    prompt: str = DEFAULT_PROMPT,
) -> str:
    """Process a single image to JSON file.
    
    Args:
        image_path: Path to image file
        output_path: Path to output JSON file
        page_number: Page number (default: 1)
        model_name: MLX model name
        prompt: Prompt for OCR extraction
        
    Returns:
        Path to generated JSON file
        
    Raises:
        FileNotFoundError: If image file doesn't exist
        OSError: If file operations fail
        RuntimeError: If model processing fails
    """
    markdown_content = process_image_with_mlx(
        image_path, model_name=model_name, prompt=prompt
    )
    
    # Extract page number from filename if possible
    extracted_page = extract_page_number(image_path)
    if extracted_page > 0:
        page_number = extracted_page
    
    # Create page JSON object
    page_obj = create_page_json(
        page_number=page_number,
        markdown=markdown_content,
    )
    
    # Ensure output directory exists
    output_path_obj = Path(output_path)
    ensure_directory_exists(str(output_path_obj.parent))
    
    # Save JSON file
    with open(output_path_obj, "w", encoding="utf-8") as f:
        json.dump(page_obj, f, ensure_ascii=False, indent=2)
    
    return str(output_path_obj)
