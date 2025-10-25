import os
import uuid
from typing import List, Tuple
from datetime import datetime
import PyPDF2
import docx
from pathlib import Path

from app.config import get_settings


class DocumentProcessor:
    """Handles document parsing and text chunking"""
    
    def __init__(self):
        self.settings = get_settings()
        self.chunk_size = self.settings.chunk_size
        self.chunk_overlap = self.settings.chunk_overlap
    
    def process_document(self, file_path: str, filename: str) -> Tuple[str, List[dict]]:
        """
        Process a document and return document_id and chunks
        
        Args:
            file_path: Path to the uploaded file
            filename: Original filename
            
        Returns:
            Tuple of (document_id, list of chunk dictionaries)
        """
        # Generate unique document ID
        document_id = str(uuid.uuid4())
        
        # Extract text based on file type
        file_extension = Path(filename).suffix.lower()
        
        if file_extension == '.pdf':
            text = self._extract_pdf(file_path)
        elif file_extension in ['.docx', '.doc']:
            text = self._extract_docx(file_path)
        elif file_extension == '.txt':
            text = self._extract_txt(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_extension}")
        
        # Clean the text
        text = self._clean_text(text)
        
        # Split into chunks
        chunks = self._create_chunks(text)
        
        # Create chunk dictionaries with metadata
        chunk_dicts = []
        for idx, chunk_text in enumerate(chunks):
            chunk_dict = {
                'chunk_id': f"{document_id}_chunk_{idx}",
                'document_id': document_id,
                'content': chunk_text,
                'chunk_index': idx,
                'metadata': {
                    'filename': filename,
                    'file_type': file_extension,
                    'chunk_index': idx,
                    'total_chunks': len(chunks),
                    'uploaded_at': datetime.now().isoformat()
                }
            }
            chunk_dicts.append(chunk_dict)
        
        return document_id, chunk_dicts
    
    def _extract_pdf(self, file_path: str) -> str:
        """Extract text from PDF file"""
        text = []
        
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    page_text = page.extract_text()
                    
                    if page_text.strip():
                        text.append(page_text)
        
        except Exception as e:
            raise ValueError(f"Error extracting PDF: {str(e)}")
        
        return "\n\n".join(text)
    
    def _extract_docx(self, file_path: str) -> str:
        """Extract text from DOCX file"""
        try:
            doc = docx.Document(file_path)
            text = []
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text.append(paragraph.text)
            
            # Also extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text)
                    if row_text:
                        text.append(" | ".join(row_text))
            
            return "\n\n".join(text)
        
        except Exception as e:
            raise ValueError(f"Error extracting DOCX: {str(e)}")
    
    # def _extract_txt(self, file_path: str) -> str:
    #     """Extract text from TXT file"""
    #     try:
    #         with open(file_path, 'r', encoding='utf-8') as file:
    #             return file.read()
    #     except UnicodeDecodeError:
    #         # Try with different encoding
    #         with open(file_path, 'r', encoding='latin-1') as file:
    #             return file.read()
    #     except Exception as e:
    #         raise ValueError(f"Error extracting TXT: {str(e)}")
        
    def _extract_txt(self, file_path: str) -> str:
        """Extract text from TXT file"""
        try:
            # Try UTF-8 first
            with open(file_path, 'r', encoding='utf-8') as file:
                text = file.read()
                # Remove BOM if present
                if text.startswith('\ufeff'):
                    text = text[1:]
                return text
        except UnicodeDecodeError:
            try:
                # Try UTF-16
                with open(file_path, 'r', encoding='utf-16') as file:
                    return file.read()
            except UnicodeDecodeError:
                # Fallback to latin-1
                with open(file_path, 'r', encoding='latin-1') as file:
                    return file.read()
        except Exception as e:
            raise ValueError(f"Error extracting TXT: {str(e)}")
    
    def _clean_text(self, text: str) -> str:
        """Clean extracted text"""
        # Remove excessive whitespace
        lines = [line.strip() for line in text.split('\n')]
        lines = [line for line in lines if line]
        
        # Join with single newlines
        cleaned = '\n'.join(lines)
        
        # Remove multiple spaces
        import re
        cleaned = re.sub(r' +', ' ', cleaned)
        
        return cleaned
    
    def _create_chunks(self, text: str) -> List[str]:
        """
        Split text into chunks with overlap using sentence-aware splitting
        
        Args:
            text: The text to chunk
            
        Returns:
            List of text chunks
        """
        # Split into sentences (simple approach)
        sentences = self._split_into_sentences(text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            # If adding this sentence would exceed chunk_size
            if current_length + sentence_length > self.chunk_size and current_chunk:
                # Save current chunk
                chunks.append(' '.join(current_chunk))
                
                # Start new chunk with overlap
                # Keep last few sentences for overlap
                overlap_text = ' '.join(current_chunk)
                if len(overlap_text) > self.chunk_overlap:
                    # Find sentences that fit in overlap
                    overlap_sentences = []
                    overlap_length = 0
                    for sent in reversed(current_chunk):
                        if overlap_length + len(sent) <= self.chunk_overlap:
                            overlap_sentences.insert(0, sent)
                            overlap_length += len(sent)
                        else:
                            break
                    current_chunk = overlap_sentences
                    current_length = overlap_length
                else:
                    current_chunk = []
                    current_length = 0
            
            current_chunk.append(sentence)
            current_length += sentence_length
        
        # Add the last chunk
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences using simple heuristics
        
        Args:
            text: The text to split
            
        Returns:
            List of sentences
        """
        import re
        
        # Simple sentence splitter
        # Split on periods, exclamation marks, question marks followed by space or newline
        sentence_endings = re.compile(r'([.!?])\s+')
        
        sentences = []
        current_pos = 0
        
        for match in sentence_endings.finditer(text):
            end_pos = match.end()
            sentence = text[current_pos:end_pos].strip()
            if sentence:
                sentences.append(sentence)
            current_pos = end_pos
        
        # Add remaining text
        remaining = text[current_pos:].strip()
        if remaining:
            sentences.append(remaining)
        
        return sentences
    
    def get_file_info(self, file_path: str) -> dict:
        """Get file information"""
        stat = os.stat(file_path)
        return {
            'size': stat.st_size,
            'created': datetime.fromtimestamp(stat.st_birthtime),
            'modified': datetime.fromtimestamp(stat.st_mtime)
        }