"""CLI entry point for OCR pipeline."""

import argparse
import sys
from pathlib import Path

from ocr_pipeline.pdf_converter import convert_pdf_to_images
from ocr_pipeline.ocr_processor import (
    process_images_to_markdown,
    process_images_to_json,
    process_image_with_mlx,
    process_image_to_json,
)
from ocr_pipeline.metadata import extract_metadata, save_metadata_to_yaml
from ocr_pipeline.utils import copy_file, ensure_directory_exists, find_image_files, extract_page_number
from ocr_pipeline.config import get_default_model


def parse_args(args=None):
    """Parse command line arguments.
    
    Args:
        args: Command line arguments (default: sys.argv[1:])
        
    Returns:
        Parsed arguments
    """
    # Handle backward compatibility: if no subcommand, insert 'process'
    if args is None:
        args = sys.argv[1:]
    else:
        args = list(args)
    
    # Check if first arg is a subcommand
    if args and not args[0].startswith('-') and args[0] not in ['convert', 'md', 'json', 'process']:
        # Insert 'process' as subcommand for backward compatibility
        args = ['process'] + args
    
    parser = argparse.ArgumentParser(
        description="Convert PDF to images and extract text using OCR with MLX models",
        prog="ocr-pipeline"
    )
    
    # Common arguments (parent parser)
    parent_parser = argparse.ArgumentParser(add_help=False)
    parent_parser.add_argument(
        "--output-dir",
        default="./output",
        help="Output directory (default: ./output)"
    )
    default_model = get_default_model()
    parent_parser.add_argument(
        "--model",
        default=default_model,
        help=f"MLX model name (default: {default_model}, can be set via OCR_PIPELINE_MODEL env var or config file)"
    )
    
    # Subcommands
    subparsers = parser.add_subparsers(
        dest="command",
        help="Available commands",
        metavar="COMMAND"
    )
    
    # Convert subcommand: PDF → images
    convert_parser = subparsers.add_parser(
        "convert",
        help="Convert PDF to images only",
        parents=[parent_parser]
    )
    convert_parser.add_argument(
        "input_pdf",
        help="Path to input PDF file"
    )
    
    # MD subcommand: images → markdown
    md_parser = subparsers.add_parser(
        "md",
        help="Convert images to markdown using OCR (supports directory or single file)",
        parents=[parent_parser]
    )
    md_parser.add_argument(
        "input_path",
        help="Path to directory containing images or path to a single image file"
    )
    md_parser.add_argument(
        "--pattern",
        default="page_*.png",
        help="Pattern to match image files when input is a directory (default: page_*.png)"
    )
    md_parser.add_argument(
        "--output",
        help="Output file path (for single image) or output directory (for directory). Default: same directory as input"
    )
    
    # JSON subcommand: images → json
    json_parser = subparsers.add_parser(
        "json",
        help="Convert images to JSON using OCR (supports directory or single file)",
        parents=[parent_parser]
    )
    json_parser.add_argument(
        "input_path",
        help="Path to directory containing images or path to a single image file"
    )
    json_parser.add_argument(
        "--pattern",
        default="page_*.png",
        help="Pattern to match image files when input is a directory (default: page_*.png)"
    )
    json_parser.add_argument(
        "--output",
        help="Output file path (for single image) or output directory (for directory). Default: same directory as input"
    )
    
    # Process subcommand: PDF → images → markdown/json (full pipeline)
    process_parser = subparsers.add_parser(
        "process",
        help="Full pipeline: convert PDF to images and extract text (default)",
        parents=[parent_parser]
    )
    process_parser.add_argument(
        "input_pdf",
        help="Path to input PDF file"
    )
    process_parser.add_argument(
        "--format",
        choices=["md", "json"],
        default="md",
        help="Output format: 'md' (default) or 'json' (ezrag page format)"
    )
    
    # Parse arguments
    parsed_args = parser.parse_args(args)
    
    return parsed_args


def validate_pdf(pdf_path: str) -> None:
    """Validate input PDF file exists.
    
    Args:
        pdf_path: Path to the PDF file
        
    Raises:
        FileNotFoundError: If PDF file doesn't exist
    """
    input_pdf_path = Path(pdf_path)
    if not input_pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")


def validate_image_dir(image_dir: str) -> None:
    """Validate image directory exists.
    
    Args:
        image_dir: Path to the image directory
        
    Raises:
        FileNotFoundError: If image directory doesn't exist
    """
    image_dir_path = Path(image_dir)
    if not image_dir_path.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not image_dir_path.is_dir():
        raise ValueError(f"Path is not a directory: {image_dir}")


def validate_image_file(image_file: str) -> None:
    """Validate image file exists.
    
    Args:
        image_file: Path to the image file
        
    Raises:
        FileNotFoundError: If image file doesn't exist
    """
    image_file_path = Path(image_file)
    if not image_file_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_file}")
    if not image_file_path.is_file():
        raise ValueError(f"Path is not a file: {image_file}")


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


def prepare_pdf_output(input_pdf: str, paths: dict) -> None:
    """Prepare PDF output: copy file and extract metadata.
    
    Args:
        input_pdf: Path to input PDF
        paths: Dictionary with output paths from setup_output_structure
        
    Raises:
        FileNotFoundError: If PDF file doesn't exist
        OSError: If file operations fail
    """
    input_pdf_path = Path(input_pdf)
    copy_file(str(input_pdf_path), str(paths["pdf_dest"]))
    metadata = extract_metadata(str(input_pdf_path))
    save_metadata_to_yaml(metadata, str(paths["metadata_path"]))


def cmd_convert(args):
    """Execute convert subcommand: PDF → images only.
    
    Args:
        args: Parsed arguments
    """
    try:
        validate_pdf(args.input_pdf)
        
        # Set up output directory structure
        paths = setup_output_structure(args.input_pdf, args.output_dir)
        
        # Prepare PDF output (copy file and extract metadata)
        prepare_pdf_output(args.input_pdf, paths)
        
        # Convert PDF to images
        input_pdf_path = Path(args.input_pdf)
        image_paths = convert_pdf_to_images(str(input_pdf_path), str(paths["images_dir"]))
        print(f"Converted {len(image_paths)} pages to images.")
        print(f"Images saved to: {paths['images_dir']}")
        print(f"Output directory: {paths['base_dir']}")
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def _get_format_extension(output_format: str) -> str:
    """Get file extension for output format.
    
    Args:
        output_format: Output format ('md' or 'json')
        
    Returns:
        File extension ('.md' or '.json')
    """
    return ".json" if output_format == "json" else ".md"


def _get_format_directory_name(output_format: str) -> str:
    """Get directory name for output format.
    
    Args:
        output_format: Output format ('md' or 'json')
        
    Returns:
        Directory name ('markdown' or 'json')
    """
    return "json" if output_format == "json" else "markdown"


def _determine_output_path(input_path: Path, output_arg: str = None, output_format: str = "md") -> Path:
    """Determine output file path for single image processing.
    
    Args:
        input_path: Path to input image file
        output_arg: Optional output path from command line
        output_format: Output format ('md' or 'json')
        
    Returns:
        Path to output file
    """
    extension = _get_format_extension(output_format)
    
    if output_arg:
        output_path = Path(output_arg)
        # If output is a directory, create filename based on input
        if output_path.is_dir() or (not output_path.exists() and not output_path.suffix):
            ensure_directory_exists(str(output_path))
            output_path = output_path / f"{input_path.stem}{extension}"
    else:
        # Default: same directory as input, with appropriate extension
        output_path = input_path.parent / f"{input_path.stem}{extension}"
    
    return output_path


def _determine_output_dir(input_dir: Path, output_arg: str = None, output_dir_arg: str = "./output", output_format: str = "md") -> Path:
    """Determine output directory for directory processing.
    
    Args:
        input_dir: Path to input directory
        output_arg: Optional output path from command line
        output_dir_arg: Optional output directory from command line
        output_format: Output format ('markdown' or 'json')
        
    Returns:
        Path to output directory
    """
    if output_arg:
        output_dir = Path(output_arg)
    elif output_dir_arg == "./output":
        # Use default: parent/{format}
        format_dir = _get_format_directory_name(output_format)
        output_dir = input_dir.parent / format_dir
    else:
        # Use specified output directory
        output_dir = Path(output_dir_arg)
    
    return output_dir


def _process_single_image(input_path: Path, output_path: Path, model_name: str, output_format: str = "md") -> None:
    """Process a single image file to markdown or JSON.
    
    Args:
        input_path: Path to input image
        output_path: Path to output file
        model_name: MLX model name
        output_format: Output format ('md' or 'json')
        
    Raises:
        FileNotFoundError: If image file doesn't exist
        ValueError: If path is not a file
        RuntimeError: If processing fails
    """
    validate_image_file(str(input_path))
    ensure_directory_exists(str(output_path.parent))
    
    print(f"Processing image: {input_path.name}")
    markdown_content = process_image_with_mlx(
        str(input_path),
        model_name=model_name
    )
    
    if output_format == "json":
        # Extract page number from filename if possible
        page_number = extract_page_number(str(input_path))
        if page_number == 0:
            page_number = 1
        
        json_path = process_image_to_json(
            str(input_path),
            str(output_path),
            page_number=page_number,
            model_name=model_name
        )
        print(f"Processing complete. JSON file saved to: {json_path}")
    else:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(markdown_content)
        print(f"Processing complete. Markdown file saved to: {output_path}")


def _process_image_directory(input_dir: Path, output_dir: Path, pattern: str, model_name: str, output_format: str = "md") -> None:
    """Process directory of images to markdown or JSON.
    
    Args:
        input_dir: Directory containing images
        output_dir: Output directory for files
        pattern: Pattern to match image files
        model_name: MLX model name
        output_format: Output format ('md' or 'json')
        
    Raises:
        FileNotFoundError: If directory doesn't exist
        ValueError: If path is not a directory or no images found
        RuntimeError: If processing fails
    """
    validate_image_dir(str(input_dir))
    image_paths = find_image_files(str(input_dir), pattern)
    print(f"Found {len(image_paths)} image files.")
    
    ensure_directory_exists(str(output_dir))
    if output_format == "json":
        process_images_to_json(image_paths, str(output_dir), model_name=model_name)
        print(f"Processing complete. JSON files saved to: {output_dir}")
    else:
        process_images_to_markdown(image_paths, str(output_dir), model_name=model_name)
        print(f"Processing complete. Markdown files saved to: {output_dir}")


def _process_images(args, output_format: str) -> None:
    """共通の画像処理ロジック（md/jsonサブコマンド用）
    
    Args:
        args: Parsed arguments
        output_format: Output format ('md' or 'json')
    """
    try:
        input_path = Path(args.input_path)
        
        if not input_path.exists():
            raise FileNotFoundError(f"Input path not found: {args.input_path}")
        
        if input_path.is_file():
            output_path = _determine_output_path(input_path, args.output, output_format=output_format)
            _process_single_image(input_path, output_path, args.model, output_format=output_format)
        elif input_path.is_dir():
            output_dir = _determine_output_dir(input_path, args.output, args.output_dir, output_format=output_format)
            _process_image_directory(input_path, output_dir, args.pattern, args.model, output_format=output_format)
        else:
            raise ValueError(f"Input path is neither a file nor a directory: {args.input_path}")
            
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_md(args):
    """Execute md subcommand: images → markdown only.
    
    Supports both directory (multiple images) and single image file.
    
    Args:
        args: Parsed arguments
    """
    _process_images(args, output_format="md")


def cmd_json(args):
    """Execute json subcommand: images → json only.
    
    Supports both directory (multiple images) and single image file.
    
    Args:
        args: Parsed arguments
    """
    _process_images(args, output_format="json")


def cmd_process(args):
    """Execute process subcommand: PDF → images → markdown/json (full pipeline).
    
    Args:
        args: Parsed arguments
    """
    try:
        validate_pdf(args.input_pdf)
        
        # Set up output directory structure
        paths = setup_output_structure(args.input_pdf, args.output_dir)
        
        # Prepare PDF output (copy file and extract metadata)
        prepare_pdf_output(args.input_pdf, paths)
        
        # Convert PDF to images
        input_pdf_path = Path(args.input_pdf)
        image_paths = convert_pdf_to_images(str(input_pdf_path), str(paths["images_dir"]))
        print(f"Converted {len(image_paths)} pages to images.")
        
        # Process images based on format
        if args.format == "json":
            json_dir = paths["base_dir"] / "json"
            ensure_directory_exists(str(json_dir))
            process_images_to_json(
                image_paths,
                str(json_dir),
                model_name=args.model
            )
            print(f"Processing complete. Output saved to: {paths['base_dir']}")
        else:
            process_images_to_markdown(
                image_paths,
                str(paths["markdown_dir"]),
                model_name=args.model
            )
            print(f"Processing complete. Output saved to: {paths['base_dir']}")
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def main():
    """Main CLI entry point."""
    args = parse_args()
    
    # Route to appropriate command handler
    if args.command == "convert":
        cmd_convert(args)
    elif args.command == "md":
        cmd_md(args)
    elif args.command == "json":
        cmd_json(args)
    elif args.command == "process":
        cmd_process(args)
    else:
        # This should not happen due to parse_args handling, but just in case
        print("Error: Unknown command. Use 'convert', 'md', 'json', or 'process'.", file=sys.stderr)
        sys.exit(1)
