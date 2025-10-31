# database_manager.py
import apsw
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from collections import defaultdict

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Менеджер для роботи з SQLite базою даних (Singleton)"""

    _instance = None
    _connections = {}

    def __new__(cls, db_path: str):
        # Створюємо окремий екземпляр для кожного шляху до БД
        if db_path not in cls._connections:
            instance = super().__new__(cls)
            cls._connections[db_path] = instance
            instance._initialized = False
        return cls._connections[db_path]

    def __init__(self, db_path: str):
        # Ініціалізуємо тільки один раз для кожного шляху
        if hasattr(self, '_initialized') and self._initialized:
            return

        self.db_path = Path(db_path)
        self.conn: Optional[apsw.Connection] = None
        self._init_connection()
        self._create_tables()
        self._create_indexes()
        self._initialized = True

        logger.info(f"DatabaseManager ініціалізовано для {db_path}")

    def _init_connection(self):
        """Ініціалізація з'єднання з базою даних"""
        try:
            self.conn = apsw.Connection(str(self.db_path))
            # Оптимізація SQLite
            cursor = self.conn.cursor()
            cursor.execute('PRAGMA foreign_keys = ON')
            cursor.execute('PRAGMA journal_mode = WAL')
            cursor.execute('PRAGMA synchronous = NORMAL')
            cursor.execute('PRAGMA cache_size = 10000')
            cursor.execute('PRAGMA temp_store = MEMORY')
        except Exception as e:
            logger.error(f"Помилка підключення до БД: {e}")
            raise

    def _create_tables(self):
        """Створення таблиць"""
        cursor = self.conn.cursor()

        # Таблиця файлів
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL UNIQUE,
                path TEXT NOT NULL,
                content TEXT,
                size INTEGER,
                total_chunks INTEGER DEFAULT 1,
                primary_language TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Таблиця мов
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS languages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                code TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Таблиця зв'язків файл-мова з confidence
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS file_languages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id INTEGER NOT NULL,
                language_id INTEGER NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.0,
                FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE,
                FOREIGN KEY (language_id) REFERENCES languages(id) ON DELETE CASCADE,
                UNIQUE(file_id, language_id)
            )
        ''')

        # Таблиця чанків
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id INTEGER NOT NULL,
                chunk_id INTEGER NOT NULL,
                chunk_text TEXT NOT NULL,
                vector_index INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE,
                UNIQUE(file_id, chunk_id)
            )
        ''')

        logger.info("Таблиці створено успішно")

    def _create_indexes(self):
        """Створення індексів для оптимізації"""
        cursor = self.conn.cursor()

        # Індекси для файлів
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_files_filename ON files(filename)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_files_primary_language ON files(primary_language)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_files_created_at ON files(created_at)')

        # Індекси для мов
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_languages_code ON languages(code)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_languages_name ON languages(name)')

        # Індекси для зв'язків файл-мова
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_file_languages_file_id ON file_languages(file_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_file_languages_language_id ON file_languages(language_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_file_languages_confidence ON file_languages(confidence)')

        # Індекси для чанків
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_chunks_file_id ON chunks(file_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_chunks_chunk_id ON chunks(chunk_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_chunks_vector_index ON chunks(vector_index)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_chunks_file_chunk ON chunks(file_id, chunk_id)')

        logger.info("Індекси створено успішно")

    @classmethod
    def get_instance(cls, db_path: str) -> 'DatabaseManager':
        """Отримання екземпляра DatabaseManager"""
        return cls(db_path)

    def add_language(self, code: str, name: str) -> int:
        """Додавання мови (або отримання існуючої)"""
        cursor = self.conn.cursor()

        # Спробуємо знайти існуючу мову
        cursor.execute('SELECT id FROM languages WHERE code = ?', (code,))
        result = cursor.fetchone()

        if result:
            return result[0]

        # Додаємо нову мову
        cursor.execute('INSERT INTO languages (code, name) VALUES (?, ?)', (code, name))
        return self.conn.last_insert_rowid()

    def add_file(self, filename: str, path: str, content: str, size: int,
                 total_chunks: int, primary_language: Optional[str] = None) -> int:
        """Додавання файлу"""
        cursor = self.conn.cursor()

        cursor.execute('''
            INSERT OR REPLACE INTO files 
            (filename, path, content, size, total_chunks, primary_language, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ''', (filename, path, content, size, total_chunks, primary_language))

        return self.conn.last_insert_rowid()

    def add_file_language(self, file_id: int, language_code: str,
                          language_name: str, confidence: float):
        """Додавання зв'язку файл-мова"""
        # Спочатку додаємо/отримуємо мову
        language_id = self.add_language(language_code, language_name)

        cursor = self.conn.cursor()
        cursor.execute('''
            INSERT OR REPLACE INTO file_languages (file_id, language_id, confidence)
            VALUES (?, ?, ?)
        ''', (file_id, language_id, confidence))

    def add_chunk(self, file_id: int, chunk_id: int, chunk_text: str,
                  vector_index: Optional[int] = None) -> int:
        """Додавання чанку"""
        cursor = self.conn.cursor()

        cursor.execute('''
            INSERT OR REPLACE INTO chunks (file_id, chunk_id, chunk_text, vector_index)
            VALUES (?, ?, ?, ?)
        ''', (file_id, chunk_id, chunk_text, vector_index))

        return self.conn.last_insert_rowid()

    def get_file_by_filename(self, filename: str) -> Optional[Dict[str, Any]]:
        """Отримання файлу за назвою"""
        cursor = self.conn.cursor()
        cursor.execute('SELECT * FROM files WHERE filename = ?', (filename,))
        result = cursor.fetchone()

        if not result:
            return None

        return {
            'id': result[0],
            'filename': result[1],
            'path': result[2],
            'content': result[3],
            'size': result[4],
            'total_chunks': result[5],
            'primary_language': result[6],
            'created_at': result[7],
            'updated_at': result[8]
        }

    def get_file_by_id(self, file_id: int) -> Optional[Dict[str, Any]]:
        """Отримання файлу за ID"""
        cursor = self.conn.cursor()
        cursor.execute('SELECT * FROM files WHERE id = ?', (file_id,))
        result = cursor.fetchone()

        if not result:
            return None

        return {
            'id': result[0],
            'filename': result[1],
            'path': result[2],
            'content': result[3],
            'size': result[4],
            'total_chunks': result[5],
            'primary_language': result[6],
            'created_at': result[7],
            'updated_at': result[8]
        }

    def get_file_languages(self, file_id: int) -> List[Dict[str, Any]]:
        """Отримання мов файлу"""
        cursor = self.conn.cursor()
        cursor.execute('''
            SELECT l.code, l.name, fl.confidence
            FROM file_languages fl
            JOIN languages l ON fl.language_id = l.id
            WHERE fl.file_id = ?
            ORDER BY fl.confidence DESC
        ''', (file_id,))

        return [
            {
                'code': row[0],
                'name': row[1],
                'confidence': row[2]
            }
            for row in cursor.fetchall()
        ]

    def get_chunks_by_file_id(self, file_id: int) -> List[Dict[str, Any]]:
        """Отримання чанків файлу"""
        cursor = self.conn.cursor()
        cursor.execute('''
            SELECT id, chunk_id, chunk_text, vector_index
            FROM chunks
            WHERE file_id = ?
            ORDER BY chunk_id
        ''', (file_id,))

        return [
            {
                'id': row[0],
                'chunk_id': row[1],
                'chunk_text': row[2],
                'vector_index': row[3]
            }
            for row in cursor.fetchall()
        ]

    def get_chunk_by_vector_index(self, vector_index: int) -> Optional[Dict[str, Any]]:
        """Отримання чанку за індексом вектора"""
        cursor = self.conn.cursor()
        cursor.execute('''
            SELECT c.id, c.file_id, c.chunk_id, c.chunk_text, c.vector_index,
                   f.filename, f.path, f.size, f.primary_language
            FROM chunks c
            JOIN files f ON c.file_id = f.id
            WHERE c.vector_index = ?
        ''', (vector_index,))

        result = cursor.fetchone()
        if not result:
            return None

        return {
            'chunk_id': result[0],
            'file_id': result[1],
            'chunk_number': result[2],
            'chunk_text': result[3],
            'vector_index': result[4],
            'filename': result[5],
            'path': result[6],
            'size': result[7],
            'primary_language': result[8]
        }

    def get_all_files(self) -> List[Dict[str, Any]]:
        """Отримання всіх файлів"""
        cursor = self.conn.cursor()
        cursor.execute('SELECT * FROM files ORDER BY filename')

        files = []
        for row in cursor.fetchall():
            file_data = {
                'id': row[0],
                'filename': row[1],
                'path': row[2],
                'content': row[3],
                'size': row[4],
                'total_chunks': row[5],
                'primary_language': row[6],
                'created_at': row[7],
                'updated_at': row[8]
            }
            files.append(file_data)

        return files

    def get_available_languages(self) -> Dict[str, int]:
        """Отримання доступних мов з кількістю файлів"""
        cursor = self.conn.cursor()
        cursor.execute('''
            SELECT l.code, COUNT(DISTINCT fl.file_id) as file_count
            FROM languages l
            JOIN file_languages fl ON l.id = fl.language_id
            GROUP BY l.code
            ORDER BY file_count DESC
        ''')

        return {row[0]: row[1] for row in cursor.fetchall()}

    def get_files_by_language(self, language_code: str) -> List[int]:
        """Отримання файлів за мовою"""
        cursor = self.conn.cursor()
        cursor.execute('''
            SELECT DISTINCT fl.file_id
            FROM file_languages fl
            JOIN languages l ON fl.language_id = l.id
            WHERE l.code = ?
        ''', (language_code,))

        return [row[0] for row in cursor.fetchall()]

    def get_chunks_by_language(self, language_code: str) -> List[int]:
        """Отримання індексів чанків за мовою"""
        cursor = self.conn.cursor()
        cursor.execute('''
            SELECT c.vector_index
            FROM chunks c
            JOIN file_languages fl ON c.file_id = fl.file_id
            JOIN languages l ON fl.language_id = l.id
            WHERE l.code = ? AND c.vector_index IS NOT NULL
            ORDER BY c.vector_index
        ''', (language_code,))

        return [row[0] for row in cursor.fetchall() if row[0] is not None]

    def remove_file(self, filename: str) -> bool:
        """Видалення файлу та всіх пов'язаних даних"""
        cursor = self.conn.cursor()

        # Спочатку перевіряємо, чи існує файл
        cursor.execute('SELECT COUNT(*) FROM files WHERE filename = ?', (filename,))
        count_before = cursor.fetchone()[0]

        if count_before == 0:
            return False

        # Видаляємо файл (завдяки CASCADE всі пов'язані дані видаляться автоматично)
        cursor.execute('DELETE FROM files WHERE filename = ?', (filename,))

        # Перевіряємо, чи файл був видалений
        cursor.execute('SELECT COUNT(*) FROM files WHERE filename = ?', (filename,))
        count_after = cursor.fetchone()[0]

        return count_after == 0

    def remove_file_by_id(self, file_id: int) -> bool:
        """Видалення файлу за ID"""
        cursor = self.conn.cursor()

        # Спочатку перевіряємо, чи існує файл
        cursor.execute('SELECT COUNT(*) FROM files WHERE id = ?', (file_id,))
        count_before = cursor.fetchone()[0]

        if count_before == 0:
            return False

        # Видаляємо файл
        cursor.execute('DELETE FROM files WHERE id = ?', (file_id,))

        # Перевіряємо, чи файл був видалений
        cursor.execute('SELECT COUNT(*) FROM files WHERE id = ?', (file_id,))
        count_after = cursor.fetchone()[0]

        return count_after == 0

    def update_chunk_vector_index(self, chunk_db_id: int, vector_index: int):
        """Оновлення індексу вектора для чанку"""
        cursor = self.conn.cursor()
        cursor.execute('''
            UPDATE chunks SET vector_index = ? WHERE id = ?
        ''', (vector_index, chunk_db_id))

    def get_stats(self) -> Dict[str, Any]:
        """Статистика бази даних"""
        cursor = self.conn.cursor()

        # Кількість файлів
        cursor.execute('SELECT COUNT(*) FROM files')
        files_count = cursor.fetchone()[0]

        # Кількість чанків
        cursor.execute('SELECT COUNT(*) FROM chunks')
        chunks_count = cursor.fetchone()[0]

        # Кількість мов
        cursor.execute('SELECT COUNT(*) FROM languages')
        languages_count = cursor.fetchone()[0]

        # Розмір бази
        db_size = self.db_path.stat().st_size / (1024 * 1024) if self.db_path.exists() else 0

        return {
            'files_count': files_count,
            'chunks_count': chunks_count,
            'languages_count': languages_count,
            'db_size_mb': round(db_size, 2)
        }

    def get_metadata_for_vector_index(self, vector_index: int) -> Dict[str, Any]:
        """Отримання метаданих для векторного індексу (для сумісності)"""
        chunk_data = self.get_chunk_by_vector_index(vector_index)
        if not chunk_data:
            return {}

        file_id = chunk_data['file_id']
        languages = self.get_file_languages(file_id)

        return {
            'filename': chunk_data['filename'],
            'path': chunk_data['path'],
            'size': chunk_data['size'],
            'chunk_id': chunk_data['chunk_number'],
            'chunk_text': chunk_data['chunk_text'],
            'primary_language': chunk_data['primary_language'],
            'detected_languages': {lang['code']: lang['confidence'] for lang in languages},
            'language_codes': [lang['code'] for lang in languages],
            'total_chunks': None  # Можна додати, якщо потрібно
        }

    def close(self):
        """Закриття з'єднання"""
        if self.conn:
            self.conn.close()
            self.conn = None

    def __del__(self):
        """Деструктор"""
        self.close()
