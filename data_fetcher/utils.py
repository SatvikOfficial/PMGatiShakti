"""
Utility functions for PMG data fetcher module
Common helper functions for file operations and data processing
"""

import json
import logging
from typing import Dict, Any, List, Union
from pathlib import Path

logger = logging.getLogger(__name__)


def ensure_directory_exists(directory_path: Union[str, Path]) -> None:
    """
    Ensure directory exists, create if it doesn't
    
    Args:
        directory_path: Path to directory
    """
    path = Path(directory_path)
    try:
        path.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Directory ensured: {path}")
    except Exception as e:
        logger.error(f"Failed to create directory {path}: {e}")
        raise


def save_json_data(data: Union[List, Dict], file_path: Union[str, Path], 
                   indent: int = 2, ensure_ascii: bool = False) -> None:
    """
    Save data to JSON file with proper error handling
    
    Args:
        data: Data to save
        file_path: Path to save file
        indent: JSON indentation
        ensure_ascii: Whether to ensure ASCII encoding
    """
    path = Path(file_path)
    
    try:
        # Ensure parent directory exists
        ensure_directory_exists(path.parent)
        
        # Write data to file
        with open(path, 'w', encoding='utf-8') as file:
            json.dump(data, file, indent=indent, ensure_ascii=ensure_ascii, default=str)
        
        logger.info(f"Saved JSON data to {path}")
        
    except Exception as e:
        logger.error(f"Failed to save JSON data to {path}: {e}")
        raise


def load_json_data(file_path: Union[str, Path]) -> Union[List, Dict]:
    """
    Load data from JSON file with proper error handling
    
    Args:
        file_path: Path to JSON file
        
    Returns:
        Loaded data
    """
    path = Path(file_path)
    
    try:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        
        with open(path, 'r', encoding='utf-8') as file:
            data = json.load(file)
        
        logger.info(f"Loaded JSON data from {path}")
        return data
        
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in file {path}: {e}")
        raise
    except Exception as e:
        logger.error(f"Failed to load JSON data from {path}: {e}")
        raise