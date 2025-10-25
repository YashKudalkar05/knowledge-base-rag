import os
import aiofiles
from pathlib import Path
from typing import BinaryIO
from fastapi import UploadFile

from app.config import get_settings


async def save_upload_file(upload_file: UploadFile, destination: str) -> str:
    """
    Save uploaded file to destination
    
    Args:
        upload_file: FastAPI UploadFile object
        destination: Directory to save file
        
    Returns:
        Full path to saved file
    """
    settings = get_settings()
    
    # Create destination directory if it doesn't exist
    os.makedirs(destination, exist_ok=True)
    
    # Create unique filename to avoid conflicts
    file_path = os.path.join(destination, upload_file.filename)
    
    # If file exists, add number suffix
    if os.path.exists(file_path):
        base_name = Path(upload_file.filename).stem
        extension = Path(upload_file.filename).suffix
        counter = 1
        while os.path.exists(file_path):
            new_filename = f"{base_name}_{counter}{extension}"
            file_path = os.path.join(destination, new_filename)
            counter += 1
    
    # Save file
    async with aiofiles.open(file_path, 'wb') as out_file:
        content = await upload_file.read()
        await out_file.write(content)
    
    return file_path


def validate_file_size(file_size: int, max_size_mb: int) -> bool:
    """
    Validate file size
    
    Args:
        file_size: Size in bytes
        max_size_mb: Maximum size in MB
        
    Returns:
        True if valid, False otherwise
    """
    max_size_bytes = max_size_mb * 1024 * 1024
    return file_size <= max_size_bytes


def validate_file_type(filename: str, allowed_extensions: list = None) -> bool:
    """
    Validate file type by extension
    
    Args:
        filename: Name of file
        allowed_extensions: List of allowed extensions (default: ['.pdf', '.docx', '.txt'])
        
    Returns:
        True if valid, False otherwise
    """
    if allowed_extensions is None:
        allowed_extensions = ['.pdf', '.docx', '.doc', '.txt']
    
    extension = Path(filename).suffix.lower()
    return extension in allowed_extensions


def format_file_size(size_bytes: int) -> str:
    """Format file size in human readable format"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"