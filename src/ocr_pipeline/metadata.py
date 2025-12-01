"""Metadata extraction and YAML generation module."""

import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any
import yaml
from pypdf import PdfReader
from pypdf.errors import PdfReadError, PdfStreamError

from ocr_pipeline.utils import ensure_directory_exists


def extract_metadata(pdf_path: str) -> Dict[str, Any]:
    """Extract metadata from PDF file.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        Dictionary containing metadata
        
    Raises:
        FileNotFoundError: If PDF file doesn't exist
        PdfReadError: If PDF reading fails
        PdfStreamError: If PDF stream is corrupted
    """
    pdf_path_obj = Path(pdf_path)
    if not pdf_path_obj.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    try:
        reader = PdfReader(str(pdf_path_obj))
    except (PdfReadError, PdfStreamError) as e:
        raise PdfReadError(f"Failed to read PDF: {pdf_path}") from e
    
    metadata = reader.metadata
    
    # Extract metadata
    result = {
        "title": metadata.get("/Title", "") if metadata else "",
        "author": metadata.get("/Author", "") if metadata else "",
        "creation_date": metadata.get("/CreationDate", "") if metadata else "",
        "modification_date": metadata.get("/ModDate", "") if metadata else "",
        "page_count": len(reader.pages),
        "source_file": pdf_path_obj.name,
        "processed_at": datetime.now().isoformat(),
    }
    
    return result


def save_metadata_to_yaml(metadata: Dict[str, Any], output_path: str) -> None:
    """Save metadata to YAML file.
    
    Args:
        metadata: Metadata dictionary
        output_path: Path to save YAML file
        
    Raises:
        OSError: If file write fails
    """
    # Ensure output directory exists
    output_path_obj = Path(output_path)
    ensure_directory_exists(str(output_path_obj.parent))
    
    with open(output_path_obj, "w", encoding="utf-8") as f:
        yaml.dump(metadata, f, allow_unicode=True, default_flow_style=False)

