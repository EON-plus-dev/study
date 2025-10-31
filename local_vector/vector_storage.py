# vector_storage.py
import faiss
import numpy as np
import asyncio
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional, Set
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import logging
from collections import defaultdict
from langdetect.detector_factory import DetectorFactory
from document_processor import DocumentProcessor
from translator import MultilingualTranslator
from database_manager import DatabaseManager
from config import config

DetectorFactory.seed = 0

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelManager:
    _instance = None
    _models = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def get_model(self, model_name: str) -> SentenceTransformer:
        if model_name not in self._models:
            self._models[model_name] = SentenceTransformer(model_name)
        return self._models[model_name]


class VectorStorage:
    """Vector Store з оптимізованою структурою БД (Singleton)"""

    _instances = {}

    def __new__(cls, model_name: str = 'all-MiniLM-L6-v2',
                storage_path: str = 'vector_storage',
                max_workers: int = config.max_workers):

        # Створюємо ключ для ідентифікації унікального сховища
        instance_key = f"{model_name}_{storage_path}"

        if instance_key not in cls._instances:
            instance = super().__new__(cls)
            cls._instances[instance_key] = instance
            instance._initialized = False

        return cls._instances[instance_key]

    def __init__(self,
                 model_name: str = 'all-MiniLM-L6-v2',
                 storage_path: str = 'vector_storage',
                 max_workers: int = config.max_workers):

        # Ініціалізуємо тільки один раз для кожного унікального сховища
        if hasattr(self, '_initialized') and self._initialized:
            return

        self.model_name: str = model_name
        self.storage_path: Path = Path(storage_path)
        self.storage_path.mkdir(exist_ok=True)
        self.max_workers: int = max_workers
        self.model_manager = ModelManager()
        self.model = self.model_manager.get_model(model_name)
        self.dimension: int = self.model.get_sentence_embedding_dimension()
        self.index: Optional[faiss.Index] = None
        self.executor: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=max_workers)
        self.translator: MultilingualTranslator = MultilingualTranslator()
        self.index_file: Path = self.storage_path / 'faiss_index.bin'
        self.db_file: Path = self.storage_path / 'metadata.db'

        # Ініціалізація менеджера БД
        self.db_manager = DatabaseManager.get_instance(str(self.db_file))

        self._load_storage()
        self._initialized = True

        logger.info(f"VectorStorage ініціалізовано для {storage_path}")

    @classmethod
    def get_instance(cls, model_name: str = 'all-MiniLM-L6-v2',
                     storage_path: str = 'vector_storage',
                     max_workers: int = config.max_workers) -> 'VectorStorage':
        """Отримання екземпляра VectorStorage"""
        return cls(model_name, storage_path, max_workers)

    @property
    def metadata(self) -> List[Dict[str, Any]]:
        """Властивість для сумісності - генерує метадані з БД"""
        if not self.index:
            return []

        metadata_list = []
        for i in range(self.index.ntotal):
            metadata = self.db_manager.get_metadata_for_vector_index(i)
            if metadata:
                metadata_list.append(metadata)

        return metadata_list

    def _load_storage(self):
        """Завантаження існуючого сховища"""
        if self.index_file.exists():
            try:
                self.index = faiss.read_index(str(self.index_file))
                logger.info(f"Завантажено індекс з {self.index.ntotal} векторів")
            except Exception as e:
                logger.error(f"Помилка завантаження індексу: {e}")
                self._create_new_index()
        else:
            self._create_new_index()

    def _create_new_index(self):
        """Створення нового індексу"""
        self.index = faiss.IndexFlatL2(self.dimension)
        logger.info("Створено новий індекс")

    # Решта методів залишаються без змін...
    async def _encode_texts_async(self, texts: List[str]) -> np.ndarray:
        """Кодування тексту"""
        loop: asyncio.AbstractEventLoop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self.executor,
            lambda: self.model.encode(texts, show_progress_bar=True)
        )

    def get_available_languages(self) -> Dict[str, int]:
        """Отримання доступних мов"""
        return self.db_manager.get_available_languages()

    async def add_documents(self, documents: List[Dict[str, Any]]) -> List[int]:
        """Додавання документів до сховища"""
        if not documents:
            return []

        added_indices = []

        for doc in documents:
            # Додаємо файл до БД
            file_id = self.db_manager.add_file(
                filename=doc['filename'],
                path=doc['path'],
                content=doc['content'],
                size=doc['size'],
                total_chunks=0,  # Поки що 0, оновимо пізніше
                primary_language=doc.get('primary_language')
            )

            # Додаємо мови файлу
            detected_languages = doc.get('detected_languages', {})
            language_names = {
                'uk': 'Ukrainian', 'en': 'English', 'ru': 'Russian',
                'de': 'German', 'fr': 'French', 'es': 'Spanish',
                # Додайте інші мови за потреби
            }

            for lang_code, confidence in detected_languages.items():
                lang_name = language_names.get(lang_code, lang_code.title())
                self.db_manager.add_file_language(file_id, lang_code, lang_name, confidence)

            # Розбиваємо на чанки
            chunks = self._split_text(doc['content'])

            # Оновлюємо кількість чанків
            cursor = self.db_manager.conn.cursor()
            cursor.execute('UPDATE files SET total_chunks = ? WHERE id = ?', (len(chunks), file_id))

            # Кодуємо чанки
            if chunks:
                vectors = await self._encode_texts_async(chunks)

                # Додаємо вектори до FAISS індексу
                start_vector_index = self.index.ntotal
                self.index.add(vectors.astype('float32'))

                # Додаємо чанки до БД
                for i, chunk_text in enumerate(chunks):
                    vector_index = start_vector_index + i
                    chunk_db_id = self.db_manager.add_chunk(
                        file_id=file_id,
                        chunk_id=i,
                        chunk_text=chunk_text,
                        vector_index=vector_index
                    )
                    added_indices.append(vector_index)

        await self._save_storage()
        return added_indices

    def _split_text(self, text: str, max_length: int = config.chunk_size) -> List[str]:
        """Розбиття тексту на чанки"""
        words: List[str] = text.split()
        chunks: List[str] = []
        current_chunk: List[str] = []
        current_length: int = 0

        for word in words:
            if current_length + len(word) + 1 > max_length and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = [word]
                current_length = len(word)
            else:
                current_chunk.append(word)
                current_length += len(word) + 1

        if current_chunk:
            chunks.append(' '.join(current_chunk))

        return chunks if chunks else [text]

    async def search_async(self, query: str, k: int = config.k, threshold: float = None) -> List[Dict[str, Any]]:
        """Пошук"""
        if not self.index or self.index.ntotal == 0:
            return []

        query_vector: np.ndarray = await self._encode_texts_async([query])
        distances, indices = self.index.search(query_vector.astype('float32'), min(k, self.index.ntotal))

        results: List[Dict[str, Any]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if threshold is None or dist <= threshold:
                metadata = self.db_manager.get_metadata_for_vector_index(idx)
                if metadata:
                    result = {
                        'metadata': metadata,
                        'distance': float(dist),
                        'similarity': 1 / (1 + dist)
                    }
                    results.append(result)

        return results

    async def _search_by_language(self, query: str, language_code: str, k: int = config.k) -> List[Dict[str, Any]]:
        """Пошук за мовою"""
        if not self.index or self.index.ntotal == 0:
            return []

        # Отримуємо індекси чанків для конкретної мови
        language_chunk_indices = self.db_manager.get_chunks_by_language(language_code)

        if not language_chunk_indices:
            return []

        query_vector: np.ndarray = await self._encode_texts_async([query])
        distances, indices = self.index.search(query_vector.astype('float32'), min(k * 5, self.index.ntotal))

        language_results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx in language_chunk_indices:
                metadata = self.db_manager.get_metadata_for_vector_index(idx)
                if metadata:
                    result = {
                        'metadata': metadata,
                        'distance': float(dist),
                        'similarity': 1 / (1 + dist)
                    }
                    language_results.append(result)

                    if len(language_results) >= k:
                        break

        return language_results

    async def multilingual_search(self,
                                  query: str,
                                  k: int = config.k,
                                  target_languages: List[str] = None,
                                  language_boost: Dict[str, float] = None) -> List[Dict[str, Any]]:
        """Багатомовний пошук"""
        if target_languages is None:
            available_languages: Dict[str, int] = self.get_available_languages()
            target_languages = list(available_languages.keys())

        if not target_languages:
            return await self.search_async(query, k)

        translations: Dict[str, str] = await self.translator.translate_query(query, target_languages)
        all_results: List[Dict[str, Any]] = []

        for lang_code, translated_query in translations.items():
            if lang_code == 'original':
                continue

            lang_results: List[Dict[str, Any]] = await self._search_by_language(translated_query, lang_code, k * 2)

            for result in lang_results:
                result['search_language'] = lang_code
                result['search_query'] = translated_query

                if language_boost and lang_code in language_boost:
                    result['similarity'] *= language_boost[lang_code]

                all_results.append(result)

        unique_results: List[Dict[str, Any]] = self._deduplicate_results(all_results)
        sorted_results: List[Dict[str, Any]] = sorted(unique_results, key=lambda x: x['similarity'], reverse=True)

        return sorted_results[:k]

    def _deduplicate_results(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Видалення дублікатів"""
        seen: Set[str] = set()
        unique_results: List[Dict[str, Any]] = []

        for result in results:
            metadata: Dict[str, Any] = result['metadata']
            key: str = f"{metadata.get('filename', '')}_{metadata.get('chunk_id', '')}"

            if key not in seen:
                seen.add(key)
                unique_results.append(result)

        return unique_results

    async def _save_storage(self):
        """Збереження сховища"""
        loop: asyncio.AbstractEventLoop = asyncio.get_event_loop()
        await loop.run_in_executor(
            self.executor,
            lambda: faiss.write_index(self.index, str(self.index_file))
        )

    async def add_files(self, file_paths: List[Path]) -> List[int]:
        """Додавання файлів"""
        processor: DocumentProcessor = DocumentProcessor()
        documents: List[Dict[str, Any]] = await processor.process_multiple_files(file_paths)
        valid_docs: List[Dict[str, Any]] = [doc for doc in documents if not isinstance(doc, Exception)]
        if not valid_docs:
            return []
        return await self.add_documents(valid_docs)

    async def remove_file(self, filename: str) -> bool:
        """Видалення файлу"""
        try:
            success = self.db_manager.remove_file(filename)
            if success:
                await self._rebuild_index()
                await self._save_storage()
            return success
        except Exception as e:
            logger.error(f"Помилка видалення файлу: {e}")
            return False

    async def _rebuild_index(self):
        """Перебудова індексу"""
        self.index = faiss.IndexFlatL2(self.dimension)

        # Отримуємо всі чанки з БД
        cursor = self.db_manager.conn.cursor()
        cursor.execute('SELECT chunk_text FROM chunks ORDER BY vector_index')
        chunks = [row[0] for row in cursor.fetchall()]

        if chunks:
            vectors = await self._encode_texts_async(chunks)
            self.index.add(vectors.astype('float32'))

            # Оновлюємо vector_index для всіх чанків
            cursor.execute('SELECT id FROM chunks ORDER BY vector_index')
            chunk_ids = [row[0] for row in cursor.fetchall()]

            for i, chunk_id in enumerate(chunk_ids):
                self.db_manager.update_chunk_vector_index(chunk_id, i)

    def get_stats(self) -> Dict[str, Any]:
        """Статистика сховища"""
        db_stats = self.db_manager.get_stats()

        return {
            'total_vectors': self.index.ntotal if self.index else 0,
            'dimension': self.dimension,
            'model_name': self.model_name,
            'storage_path': str(self.storage_path),
            'available_languages': self.get_available_languages(),
            'index_size_mb': self.index_file.stat().st_size / (1024 * 1024) if self.index_file.exists() else 0,
            'metadata_format': 'sqlite_normalized',
            **db_stats
        }

    def __del__(self):
        """Очищення ресурсів"""
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=True)
        if hasattr(self, 'db_manager'):
            self.db_manager.close()
