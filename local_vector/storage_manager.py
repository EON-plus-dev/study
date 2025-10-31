from typing import List, Dict, Any, Optional
from pathlib import Path
import logging
from langdetect.detector_factory import DetectorFactory

from search_engine import VectorSearching
from vector_storage import VectorStorage

DetectorFactory.seed = 0

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StorageManager:
    """
    Головний клас для управління векторним сховищем документів

    Забезпечує простий і зрозумілий API для:
    - Додавання та видалення документів
    - Пошуку з різними алгоритмами
    - Отримання інформації про файли
    - Управління сховищем
    """

    def __init__(self,
                 storage_path: str = 'vector_storage',
                 model_name: str = 'all-MiniLM-L6-v2',
                 max_workers: int = 4):
        """
        Ініціалізація менеджера сховища

        Args:
            storage_path: Шлях до сховища
            model_name: Назва моделі для векторизації
            max_workers: Кількість потоків для обробки
        """
        self.storage_path: str = storage_path
        self.model_name: str  = model_name
        self.max_workers: int = max_workers

        # Ініціалізуємо компоненти
        self._storage: VectorStorage = VectorStorage(
            model_name=model_name,
            storage_path=storage_path,
            max_workers=max_workers
        )
        self._search_engine: VectorSearching = VectorSearching(
            model_name=model_name,
            storage_path=storage_path,
            max_workers=max_workers
        )

        logger.info(f"Ініціалізовано DocumentStorageManager з {len(self._storage.metadata)} документів")

    # ==================== УПРАВЛІННЯ ФАЙЛАМИ ====================

    async def add_files(self, file_paths: List[str]) -> Dict[str, Any]:
        """
        Додавання файлів до сховища

        Args:
            file_paths: Список шляхів до файлів

        Returns:
            Словник з результатами додавання
        """
        try:
            path_objects: List[Path] = [Path(p) for p in file_paths]
            indices: List[int] = await self._storage.add_files(path_objects)

            # Оновлюємо пошуковий движок
            await self._sync_search_engine()

            return {
                'success': True,
                'added_files': len(file_paths),
                'total_chunks': len(indices),
                'indices': indices,
                'message': f'Успішно додано {len(file_paths)} файлів ({len(indices)} частин)'
            }
        except Exception as e:
            logger.error(f"Помилка додавання файлів: {e}")
            return {
                'success': False,
                'error': str(e),
                'message': 'Помилка при додаванні файлів'
            }

    async def remove_file(self, filename: str) -> Dict[str, Any]:
        """
        Видалення файлу зі сховища

        Args:
            filename: Назва файлу для видалення

        Returns:
            Результат операції
        """
        try:
            success: bool = await self._storage.remove_file(filename)

            if success:
                await self._sync_search_engine()
                return {
                    'success': True,
                    'message': f'Файл "{filename}" успішно видалено'
                }
            else:
                return {
                    'success': False,
                    'message': f'Файл "{filename}" не знайдено'
                }
        except Exception as e:
            logger.error(f"Помилка видалення файлу: {e}")
            return {
                'success': False,
                'error': str(e),
                'message': f'Помилка при видаленні файлу "{filename}"'
            }

    async def remove_files_by_indices(self, indices: List[int]) -> Dict[str, Any]:
        """
        Видалення документів за індексами

        Args:
            indices: Список індексів для видалення

        Returns:
            Результат операції
        """
        try:
            success: bool = await self._storage.remove_documents_by_ids(indices)

            if success:
                await self._sync_search_engine()
                return {
                    'success': True,
                    'message': f'Успішно видалено {len(indices)} документів'
                }
            else:
                return {
                    'success': False,
                    'message': 'Не вдалося видалити документи'
                }
        except Exception as e:
            logger.error(f"Помилка видалення документів: {e}")
            return {
                'success': False,
                'error': str(e),
                'message': 'Помилка при видаленні документів'
            }

    # ==================== ПОШУК ====================

    async def search(self,
                     query: str,
                     limit: int = 5,
                     search_type: str = 'smart',
                     target_files: List[str] = None,
                     target_languages: List[str] = None,
                     **kwargs) -> List[Dict[str, Any]]:
        """
        Універсальний пошук документів

        Args:
            query: Пошуковий запит
            limit: Кількість результатів
            search_type: Тип пошуку ('smart', 'semantic', 'multilingual', 'hybrid')
            target_files: Список файлів для пошуку
            target_languages: Список мов для пошуку
            **kwargs: Додаткові параметри пошуку

        Returns:
            Список результатів пошуку
        """
        try:
            if search_type == 'smart':
                return await self._search_engine.multilingual_smart_search(
                    query=query,
                    k=limit,
                    target_files=target_files,
                    target_languages=target_languages,
                    **kwargs
                )
            elif search_type == 'semantic':
                return await self._search_engine.search_async(
                    query=query,
                    k=limit,
                    target_files=target_files
                )
            elif search_type == 'multilingual':
                return await self._search_engine.multilingual_search(
                    query=query,
                    k=limit,
                    target_files=target_files,
                    target_languages=target_languages,
                    **kwargs
                )
            elif search_type == 'hybrid':
                return await self._search_engine.smart_hybrid_search_with_combinations(
                    query=query,
                    k=limit,
                    target_files=target_files,
                    **kwargs
                )
            else:
                raise ValueError(f"Невідомий тип пошуку: {search_type}")

        except Exception as e:
            logger.error(f"Помилка пошуку: {e}")
            return []

    async def search_smart(self, query: str, limit: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """Розумний пошук (рекомендований)"""
        return await self.search(query, limit, 'smart', **kwargs)

    async def search_semantic(self, query: str, limit: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """Семантичний пошук"""
        return await self.search(query, limit, 'semantic', **kwargs)

    async def search_multilingual(self, query: str, limit: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """Мультимовний пошук"""
        return await self.search(query, limit, 'multilingual', **kwargs)

    async def search_hybrid(self, query: str, limit: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """Гібридний пошук"""
        return await self.search(query, limit, 'hybrid', **kwargs)

    # ==================== ОТРИМАННЯ ІНФОРМАЦІЇ ====================

    async def get_file_content(self, filename: str) -> Optional[Dict[str, Any]]:
        """
        Отримання повного контенту файлу

        Args:
            filename: Назва файлу

        Returns:
            Контент файлу або None
        """
        return await self._storage.get_full_file_content(filename)

    async def get_files_content(self, filenames: List[str]) -> List[Dict[str, Any]]:
        """
        Отримання контенту кількох файлів

        Args:
            filenames: Список назв файлів

        Returns:
            Список контенту файлів
        """
        return await self._storage.get_files_content_by_names(filenames)

    async def get_chunk_info(self, index: int) -> Optional[Dict[str, Any]]:
        """
        Отримання інформації про конкретний чанк

        Args:
            index: Індекс чанка

        Returns:
            Інформація про чанк
        """
        return await self._storage.get_chunk_info(index)

    async def get_file_indices(self, filename: str) -> List[int]:
        """
        Отримання індексів всіх частин файлу

        Args:
            filename: Назва файлу

        Returns:
            Список індексів
        """
        return await self._storage.find_file_indices(filename)

    async def list_files(self) -> List[Dict[str, Any]]:
        """
        Отримання списку всіх файлів у сховищі

        Returns:
            Список файлів з метаданими
        """
        return await self._storage.get_available_files_with_indices()

    async def list_files_simple(self) -> List[str]:
        """
        Простий список назв файлів

        Returns:
            Список назв файлів
        """
        return self._search_engine.get_available_files()

    async def get_storage_summary(self) -> Dict[str, Any]:
        """
        Отримання зведеної інформації про сховище

        Returns:
            Зведена інформація
        """
        return await self._storage.get_files_summary()

    async def get_storage_stats(self) -> Dict[str, Any]:
        """
        Отримання статистики сховища

        Returns:
            Статистика сховища
        """
        return self._storage.get_stats()

    async def get_available_languages(self) -> Dict[str, int]:
        """
        Отримання доступних мов

        Returns:
            Словник мов та кількості документів
        """
        return self._storage.get_available_languages()

    # ==================== СЛУЖБОВІ МЕТОДИ ====================

    async def _sync_search_engine(self):
        """Синхронізація пошукового движка з основним сховищем"""
        try:
            # Перезавантажуємо пошуковий движок
            self._search_engine = VectorSearching(
                model_name=self.model_name,
                storage_path=self.storage_path,
                max_workers=self.max_workers
            )
            logger.info("Пошуковий движок синхронізовано")
        except Exception as e:
            logger.error(f"Помилка синхронізації пошукового движка: {e}")

    async def rebuild_index(self) -> Dict[str, Any]:
        """
        Перебудова індексу сховища

        Returns:
            Результат операції
        """
        try:
            await self._storage.rebuild_index()
            await self._sync_search_engine()
            return {
                'success': True,
                'message': 'Індекс успішно перебудовано'
            }
        except Exception as e:
            logger.error(f"Помилка перебудови індексу: {e}")
            return {
                'success': False,
                'error': str(e),
                'message': 'Помилка при перебудові індексу'
            }

    def __del__(self):
        """Очищення ресурсів"""
        if hasattr(self, '_storage'):
            del self._storage
        if hasattr(self, '_search_engine'):
            del self._search_engine

def create_storage_manager(storage_path: str = 'vector_storage',
                           model_name: str = 'all-MiniLM-L6-v2',
                           max_workers: int = 4) -> StorageManager:
    """
    Створення менеджера сховища документів

    Args:
        storage_path: Шлях до сховища
        model_name: Назва моделі
        max_workers: Кількість потоків

    Returns:
        Екземпляр DocumentStorageManager
    """
    return StorageManager(
        storage_path=storage_path,
        model_name=model_name,
        max_workers=max_workers
    )