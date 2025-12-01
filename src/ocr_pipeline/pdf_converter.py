"""PDF to image conversion module."""

import os
from pathlib import Path
from typing import List
from pdf2image import convert_from_path

from ocr_pipeline.utils import ensure_directory_exists


def convert_pdf_to_images(pdf_path: str, output_dir: str) -> List[str]:
    """Convert PDF pages to images.
    
    Args:
        pdf_path: Path to the PDF file
        output_dir: Directory to save the images
        
    Returns:
        List of generated image file paths
        
    Raises:
        FileNotFoundError: If PDF file doesn't exist
        OSError: If conversion fails
    """
    pdf_path_obj = Path(pdf_path)
    if not pdf_path_obj.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    # Ensure output directory exists
    output_dir_obj = Path(output_dir)
    ensure_directory_exists(str(output_dir_obj))
    
    # Convert PDF to images
    images = convert_from_path(str(pdf_path_obj))
    
    # Save images with sequential numbering
    image_paths = []
    for i, image in enumerate(images, start=1):
        image_filename = f"page_{i:03d}.png"
        image_path = output_dir_obj / image_filename
        image.save(str(image_path), "PNG")
        image_paths.append(str(image_path))
    
    return image_paths

