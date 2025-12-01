"""Utility functions for OCR pipeline."""

import os
import shutil
from pathlib import Path
from typing import List
import glob


def copy_file(source: str, destination: str) -> None:
    """Copy a file from source to destination.
    
    Args:
        source: Source file path
        destination: Destination file path
        
    Raises:
        FileNotFoundError: If source file doesn't exist
        OSError: If file copy fails
    """
    shutil.copy2(source, destination)


def ensure_directory_exists(path: str) -> None:
    """Ensure a directory exists, creating it if necessary.
    
    Args:
        path: Directory path to ensure exists
        
    Raises:
        OSError: If directory creation fails
    """
    os.makedirs(path, exist_ok=True)


def extract_page_number(filepath: str) -> int:
    """Extract page number from filename like 'page_001.png'.
    
    Args:
        filepath: Path to image file
        
    Returns:
        Page number, or 0 if parsing fails
    """
    filename = Path(filepath).stem
    try:
        # Extract number after 'page_'
        number_str = filename.split('_')[1]
        return int(number_str)
    except (IndexError, ValueError):
        # If parsing fails, return 0 for sorting
        return 0


def find_image_files(image_dir: str, pattern: str = "page_*.png") -> List[str]:
    """Find image files in a directory matching the pattern and return sorted list.
    
    Args:
        image_dir: Directory path to search for images
        pattern: Glob pattern to match image files (default: "page_*.png")
        
    Returns:
        List of image file paths, sorted by page number
        
    Raises:
        FileNotFoundError: If image directory doesn't exist
        ValueError: If no images found
    """
    image_dir_obj = Path(image_dir)
    if not image_dir_obj.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not image_dir_obj.is_dir():
        raise ValueError(f"Path is not a directory: {image_dir}")
    
    # Find all matching image files
    search_pattern = str(image_dir_obj / pattern)
    image_files = glob.glob(search_pattern)
    
    if not image_files:
        raise ValueError(f"No image files found matching pattern '{pattern}' in {image_dir}")
    
    # Sort by page number
    image_files.sort(key=extract_page_number)
    return image_files

