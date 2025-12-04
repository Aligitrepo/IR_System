"""
Utility functions for the IR system.
"""
import os
import time
import pickle
import logging
from functools import wraps
from typing import Any, Dict, List
import json

from config import LOG_LEVEL, LOG_FORMAT


def setup_logging(name: str = 'IR_System') -> logging.Logger:
    """Set up logging configuration."""
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL),
        format=LOG_FORMAT
    )
    return logging.getLogger(name)


def timer(func):
    """Decorator to measure function execution time."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        logger = logging.getLogger('IR_System')
        logger.info(f"{func.__name__} took {end_time - start_time:.4f} seconds")
        return result
    return wrapper


def save_pickle(obj: Any, filepath: str) -> None:
    """Save object to pickle file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)
    logger = logging.getLogger('IR_System')
    logger.info(f"Saved to {filepath}")


def load_pickle(filepath: str) -> Any:
    """Load object from pickle file."""
    with open(filepath, 'rb') as f:
        obj = pickle.load(f)
    logger = logging.getLogger('IR_System')
    logger.info(f"Loaded from {filepath}")
    return obj


def save_json(obj: Any, filepath: str, indent: int = 2) -> None:
    """Save object to JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False)
    logger = logging.getLogger('IR_System')
    logger.info(f"Saved JSON to {filepath}")


def load_json(filepath: str) -> Any:
    """Load object from JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        obj = json.load(f)
    logger = logging.getLogger('IR_System')
    logger.info(f"Loaded JSON from {filepath}")
    return obj


def get_file_size_mb(filepath: str) -> float:
    """Get file size in megabytes."""
    return os.path.getsize(filepath) / (1024 * 1024)


def highlight_text(text: str, terms: List[str], max_length: int = 200) -> str:
    """
    Highlight search terms in text and return a snippet.
    
    Args:
        text: Original text
        terms: Terms to highlight
        max_length: Maximum length of snippet
    
    Returns:
        Text snippet with highlighted terms
    """
    text_lower = text.lower()
    
    # Find first occurrence of any term
    first_pos = len(text)
    for term in terms:
        pos = text_lower.find(term.lower())
        if pos != -1 and pos < first_pos:
            first_pos = pos
    
    # Extract snippet around the term
    if first_pos < len(text):
        start = max(0, first_pos - 50)
        end = min(len(text), first_pos + max_length - 50)
        snippet = text[start:end]
        
        # Add ellipsis
        if start > 0:
            snippet = "..." + snippet
        if end < len(text):
            snippet = snippet + "..."
    else:
        snippet = text[:max_length]
        if len(text) > max_length:
            snippet += "..."
    
    # Highlight terms (simple uppercase for CLI)
    for term in terms:
        # Case-insensitive replacement while preserving original case
        import re
        pattern = re.compile(re.escape(term), re.IGNORECASE)
        snippet = pattern.sub(lambda m: f"**{m.group(0)}**", snippet)
    
    return snippet


def format_results(results: List[Dict], query_terms: List[str], max_results: int = 10) -> str:
    """
    Format search results for display.
    
    Args:
        results: List of result dictionaries
        query_terms: Query terms for highlighting
        max_results: Maximum number of results to display
    
    Returns:
        Formatted string
    """
    if not results:
        return "No results found."
    
    output = []
    output.append(f"\nFound {len(results)} results:\n")
    output.append("=" * 80)
    
    for i, result in enumerate(results[:max_results], 1):
        output.append(f"\n{i}. Score: {result['score']:.4f}")
        output.append(f"   Type: {result['type']}")
        output.append(f"   Heading: {result['heading']}")
        output.append(f"   Date: {result['date']}")
        
        # Show snippet with highlighted terms
        snippet = highlight_text(result['content'], query_terms)
        output.append(f"   Preview: {snippet}")
        output.append("-" * 80)
    
    if len(results) > max_results:
        output.append(f"\n... and {len(results) - max_results} more results")
    
    return "\n".join(output)
