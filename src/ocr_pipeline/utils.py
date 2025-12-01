"""Utility functions for OCR pipeline."""

import os
import shutil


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

