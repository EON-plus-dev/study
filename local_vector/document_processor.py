import asyncio
from typing import List, Dict, Any, Optional, Set, Coroutine
from pathlib import Path
import logging
from docx import Document
import fitz
import PyPDF2
from langdetect.detector_factory import DetectorFactory
import chardet
import mimetypes
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
from striprtf.striprtf import rtf_to_text

from language_detector import LanguageDetector

DetectorFactory.seed = 0

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentProcessor:
    """Class for Processing Various File Types with Language Detection"""

    def __init__(self):
        self.supported_formats: Set[str] = {
            '.txt', '.md', '.json', '.csv', '.docx', '.pdf', '.py', '.js', '.html',
            '.css', '.xml', '.yaml', '.yml', '.ini', '.cfg', '.log', '.sql', '.sh',
            '.bat', '.ps1', '.php', '.java', '.cpp', '.c', '.h', '.cs', '.rb', '.go',
            '.rs', '.swift', '.kt', '.scala', '.r', '.m', '.pl', '.lua', '.tex',
            '.rtf', '.odt', '.epub', '.tsv'
        }

        self.media_formats: Set[str] = {
            '.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp', '.svg',
            '.mp4', '.avi', '.mov', '.wmv', '.flv', '.mkv', '.webm', '.m4v',
            '.mp3', '.wav', '.flac', '.aac', '.ogg', '.wma', '.m4a',
            '.zip', '.rar', '.7z', '.tar', '.gz', '.bz2', '.xz',
            '.exe', '.dll', '.so', '.dylib', '.bin', '.iso', '.dmg'
        }

        self.language_detector: LanguageDetector = LanguageDetector()

    @staticmethod
    def _is_text_file(file_path: Path) -> bool:
        """Checks if the File is Textual"""
        try:
            mime_type, _ = mimetypes.guess_type(str(file_path))
            if mime_type and mime_type.startswith('text/'):
                return True

            with open(file_path, 'rb') as f:
                raw_data: bytes = f.read(8192)

            if b'\x00' in raw_data:
                return False

            detected: Dict[str, Any] = chardet.detect(raw_data)
            return detected['confidence'] > 0.7

        except Exception as e:
            logger.warning(f"File Content Detection Error {file_path}: {e}")
            return False

    async def process_file(self, file_path: Path) -> Dict[str, Any]:
        """Asynchronous File Processing with Language Detection"""
        file_extension: str = file_path.suffix.lower()

        if file_extension in self.media_formats:
            raise ValueError(f"Media File Skipped: {file_path.suffix}")

        if file_extension in self.supported_formats:
            return await self._process_known_format(file_path)

        if not DocumentProcessor._is_text_file(file_path):
            raise ValueError(f"File Contains No Text: {file_path.suffix}")

        return await self._process_text_file(file_path)

    async def _process_known_format(self, file_path: Path) -> Dict[str, Any]:
        """Processing Files of Known Formats"""
        try:
            if file_path.suffix.lower() == '.docx':
                content: str = await self._process_docx(file_path)
            elif file_path.suffix.lower() == '.pdf':
                content: str = await self._process_pdf(file_path)
            elif file_path.suffix.lower() == '.rtf':
                content: str = await self._process_rtf(file_path)
            elif file_path.suffix.lower() == '.epub':
                content: str = await self._process_epub(file_path)
            else:
                content: str = await self._read_text_with_encoding(file_path)

            return await self._create_result(file_path, content)

        except Exception as e:
            logger.error(f"File Processing Error {file_path}: {e}")
            raise

    async def _process_text_file(self, file_path: Path) -> Dict[str, Any]:
        """Processing Text Files with Auto-Encoding Detection"""
        try:
            content: str  = await self._read_text_with_encoding(file_path)
            return await self._create_result(file_path, content)
        except Exception as e:
            logger.error(f"Text File Processing Error {file_path}: {e}")
            raise

    async def _read_text_with_encoding(self, file_path: Path) -> str:
        """Reading Text File with Auto-Encoding Detection"""
        loop: asyncio.AbstractEventLoop = asyncio.get_event_loop()

        def read_with_detection():
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
            except UnicodeDecodeError:
                pass

            with open(file_path, 'rb') as f:
                raw_data: bytes = f.read()
                detected: Dict[str, Any] = chardet.detect(raw_data)
                encoding: str = detected['encoding'] or 'utf-8'

            try:
                return raw_data.decode(encoding)
            except UnicodeDecodeError:
                return raw_data.decode('utf-8', errors='ignore')

        return await loop.run_in_executor(None, read_with_detection)

    async def _create_result(self, file_path: Path, content: str) -> Dict[str, Any]:
        """Creating Processing Results"""
        detected_languages: Dict[str, float] = self.language_detector.detect_languages_in_chunks(content)
        primary_language: Optional[str] = self.language_detector.detect_primary_language(content)

        return {
            'content': content,
            'filename': file_path.name,
            'path': str(file_path),
            'size': file_path.stat().st_size,
            'detected_languages': detected_languages,
            'primary_language': primary_language,
            'language_codes': list(detected_languages.keys()) if detected_languages else []
        }

    async def _process_rtf(self, file_path: Path) -> str:
        """Processing RTF Files"""
        try:
            loop: asyncio.AbstractEventLoop = asyncio.get_event_loop()

            def read_rtf():
                with open(file_path, 'r', encoding='utf-8') as f:
                    return rtf_to_text(f.read())

            return await loop.run_in_executor(None, read_rtf)
        except Exception as e:
            logger.error(f"RTF File Processing Error {file_path}: {e}")
            return await self._read_text_with_encoding(file_path)

    async def _process_epub(self, file_path: Path) -> str:
        """Processing EPUB Files"""
        try:
            loop: asyncio.AbstractEventLoop = asyncio.get_event_loop()
            def read_epub():
                book: epub.EpubBook = epub.read_epub(str(file_path))
                content: List[str] = []

                for item in book.get_items():
                    if item.get_type() == ebooklib.ITEM_DOCUMENT:
                        soup: BeautifulSoup = BeautifulSoup(item.get_content(), 'html.parser')
                        text: str = soup.get_text()
                        if text.strip():
                            content.append(text.strip())

                return '\n'.join(content)

            return await loop.run_in_executor(None, read_epub)
        except Exception as e:
            logger.error(f"EPUB File Processing Error {file_path}: {e}")
            return await self._read_text_with_encoding(file_path)

    async def process_multiple_files(self, file_paths: List[Path]) -> List[Dict[str, Any]]:
        """Parallel Processing of Multiple Files"""
        try:
            path_objects: List[Path] = [Path(p) if isinstance(p, str) else p for p in file_paths]
            tasks: List[Coroutine] = [self.process_file(path) for path in path_objects]
            return await asyncio.gather(*tasks, return_exceptions=True)
        except Exception as e:
            logger.error(f"Multiple File Processing Error: {e}")
            raise

    async def _process_pdf(self, file_path: Path) -> str:
        """Processing PDF Files"""

        async def read_pdf():
            try:
                doc: fitz.Document = fitz.open(str(file_path))
                text_content: List[str] = []
                for page in doc:
                    text: str = page.get_text()
                    if text.strip():
                        text_content.append(text.strip())
                doc.close()
                return '\n'.join(text_content)
            except Exception:
                return self._read_pdf_pypdf2(file_path)

        return await read_pdf()

    async def _read_pdf_pypdf2(self, file_path: Path) -> str:
        """Fallback Method for Reading PDF"""
        try:
            text_content: List[str] = []
            with open(file_path, 'rb') as file:
                pdf_reader: PyPDF2.PdfReader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text: str = page.extract_text()
                    if text.strip():
                        text_content.append(text.strip())
            return '\n'.join(text_content)
        except Exception:
            return await self._read_text_with_encoding(file_path)

    async def _process_docx(self, file_path: Path) -> str:
        """Processing .docx Files"""
        try:
            async def read_docx():
                doc: Document = Document(str(file_path))
                paragraphs: List[str] = []
                for paragraph in doc.paragraphs:
                    if paragraph.text.strip():
                        paragraphs.append(paragraph.text.strip())
                return '\n'.join(paragraphs)
            return await read_docx()
        except Exception:
            return await self._read_text_with_encoding(file_path)