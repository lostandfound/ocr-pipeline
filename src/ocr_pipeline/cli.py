"""CLI entry point for OCR pipeline."""

import argparse
import os
import sys
from pathlib import Path

from ocr_pipeline.pdf_converter import convert_pdf_to_images
from ocr_pipeline.ocr_processor import process_images_to_markdown
from ocr_pipeline.metadata import extract_metadata, save_metadata_to_yaml
from ocr_pipeline.utils import copy_file, ensure_directory_exists


def parse_args(args=None):
    """Parse command line arguments.
    
    Args:
        args: Command line arguments (default: sys.argv[1:])
        
    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="Convert PDF to images and extract text using OCR"
    )
    parser.add_argument(
        "input_pdf",
        help="Path to input PDF file"
    )
    parser.add_argument(
        "--output-dir",
        default="./output",
        help="Output directory (default: ./output)"
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Ollama API URL (default: http://localhost:11434)"
    )
    
    return parser.parse_args(args)


def validate_input(pdf_path: str) -> None:
    """Validate input PDF file exists.
    
    Args:
        pdf_path: Path to the PDF file
        
    Raises:
        FileNotFoundError: If PDF file doesn't exist
    """
    input_pdf_path = Path(pdf_path)
    if not input_pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")


def setup_output_structure(input_pdf: str, output_dir: str) -> dict:
    """Set up output directory structure.
    
    Args:
        input_pdf: Path to input PDF file
        output_dir: Base output directory
        
    Returns:
        Dictionary with paths: base_dir, images_dir, markdown_dir, pdf_dest, metadata_path
    """
    input_pdf_path = Path(input_pdf)
    pdf_basename = input_pdf_path.stem
    base_dir = Path(output_dir) / pdf_basename
    
    # Create output directory structure
    ensure_directory_exists(str(base_dir))
    images_dir = base_dir / "images"
    markdown_dir = base_dir / "markdown"
    ensure_directory_exists(str(images_dir))
    ensure_directory_exists(str(markdown_dir))
    
    return {
        "base_dir": base_dir,
        "images_dir": images_dir,
        "markdown_dir": markdown_dir,
        "pdf_dest": base_dir / input_pdf_path.name,
        "metadata_path": base_dir / "metadata.yaml",
    }


def main():
    """Main CLI entry point."""
    args = parse_args()
    
    try:
        # Validate input PDF
        validate_input(args.input_pdf)
        
        # Set up output directory structure
        paths = setup_output_structure(args.input_pdf, args.output_dir)
        
        input_pdf_path = Path(args.input_pdf)
        
        # Copy PDF file
        copy_file(str(input_pdf_path), str(paths["pdf_dest"]))
        
        # Extract metadata
        metadata = extract_metadata(str(input_pdf_path))
        save_metadata_to_yaml(metadata, str(paths["metadata_path"]))
        
        # Convert PDF to images
        image_paths = convert_pdf_to_images(str(input_pdf_path), str(paths["images_dir"]))
        
        # Process images to Markdown
        process_images_to_markdown(image_paths, str(paths["markdown_dir"]), args.ollama_url)
        
        print(f"Processing complete. Output saved to: {paths['base_dir']}")
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

