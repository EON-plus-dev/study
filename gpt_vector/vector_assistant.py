"""
Скрипт для роботи з векторним асистентом OpenAI

Цей скрипт:
1. Управляє конфігурацією векторного асистента (збереження ID)
2. Створює інфраструктуру при першому запуску (векторне сховище, асистент, thread)
3. Завантажує ненормалізовані файли (XLSX, PDF) до векторного сховища
4. Виконує запити до асистента через векторний пошук

На відміну від агента з function calls, векторний асистент:
- Працює з оригінальними файлами без нормалізації
- Використовує семантичний пошук у векторному просторі
- Не має доступу до структурованих функцій
"""

import os
import json
import asyncio
from pathlib import Path
from typing import Dict, Any, Optional
from vector_storage import VectorStorage


class VectorAssistantManager:
    """Менеджер для роботи з векторним асистентом"""
    
    def __init__(self, 
                 config_file: str = "vector_assistant_config.json",
                 data_dir: str = "../test_data/anketa"):
        """
        Ініціалізація менеджера
        
        Args:
            config_file: Файл конфігурації
            data_dir: Директорія з даними
        """
        self.config_file = Path(config_file)
        self.data_dir = Path(data_dir)
        self.config: Dict[str, Any] = {}
        self.vector_storage = VectorStorage()
        
    def load_config(self) -> bool:
        """
        Завантажує конфігурацію з файлу
        
        Returns:
            True якщо конфігурація завантажена, False якщо файл не існує
        """
        if not self.config_file.exists():
            print(f"Конфігураційний файл {self.config_file} не знайдено")
            return False
        
        try:
            with open(self.config_file, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
            print(f"✓ Конфігурація завантажена з {self.config_file}")
            print(f"  - Vector Store ID: {self.config.get('vector_store_id')}")
            print(f"  - Assistant ID: {self.config.get('assistant_id')}")
            print(f"  - Thread ID: {self.config.get('thread_id')}")
            print(f"  - Завантажено файлів: {self.config.get('files_count', 0)}")
            return True
        except Exception as e:
            print(f"Помилка при завантаженні конфігурації: {e}")
            return False
    
    def save_config(self):
        """Зберігає конфігурацію у файл"""
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, ensure_ascii=False, indent=2)
            print(f"✓ Конфігурація збережена у {self.config_file}")
        except Exception as e:
            print(f"Помилка при збереженні конфігурації: {e}")
    
    async def collect_files(self) -> list:
        """
        Збирає всі файли для завантаження
        
        Returns:
            Список кортежів (file_path, file_bytes, file_name)
        """
        print(f"\nЗбір файлів з директорії {self.data_dir}...")
        files_to_upload = []
        
        # Перебираємо всі субдиректорії
        subdirs = sorted([d for d in self.data_dir.iterdir() if d.is_dir()], 
                        key=lambda x: int(x.name) if x.name.isdigit() else 0)
        
        for subdir in subdirs:
            # Шукаємо файли анкет та призначень
            for file_path in subdir.iterdir():
                if file_path.suffix in ['.xlsx', '.pdf']:
                    try:
                        with open(file_path, 'rb') as f:
                            file_bytes = f.read()
                        files_to_upload.append((str(file_path), file_bytes, file_path.name))
                        print(f"  + {file_path.name}")
                    except Exception as e:
                        print(f"  ✗ Помилка читання {file_path.name}: {e}")
        
        print(f"\nЗібрано {len(files_to_upload)} файлів для завантаження")
        return files_to_upload
    
    async def create_vector_store(self) -> Optional[str]:
        """
        Створює векторне сховище
        
        Returns:
            ID векторного сховища або None
        """
        print("\n" + "="*60)
        print("СТВОРЕННЯ ВЕКТОРНОГО СХОВИЩА")
        print("="*60)
        
        result = await self.vector_storage.create_vector_store(
            name="Медичні анкети - Векторне сховище"
        )
        
        if result and isinstance(result, dict):
            vector_store_id = result.get('id')
            print(f"✓ Векторне сховище створено: {vector_store_id}")
            return vector_store_id
        else:
            print("✗ Помилка створення векторного сховища")
            return None
    
    async def upload_files_to_store(self, vector_store_id: str) -> int:
        """
        Завантажує файли до векторного сховища
        
        Args:
            vector_store_id: ID векторного сховища
            
        Returns:
            Кількість успішно завантажених файлів
        """
        print("\n" + "="*60)
        print("ЗАВАНТАЖЕННЯ ФАЙЛІВ ДО ВЕКТОРНОГО СХОВИЩА")
        print("="*60)
        
        files = await self.collect_files()
        uploaded_count = 0
        
        for file_path, file_bytes, file_name in files:
            print(f"\nЗавантаження {file_name}...")
            
            # Завантажуємо файл до OpenAI
            upload_result = await self.vector_storage.upload_file_to_openai(
                file_bytes=file_bytes,
                file_name=file_name
            )
            
            if upload_result and isinstance(upload_result, dict):
                file_id = upload_result.get('id')
                print(f"  ✓ Файл завантажено: {file_id}")
                
                # Додаємо файл до векторного сховища
                add_result = await self.vector_storage.add_file_to_vector_store(
                    vector_store_id=vector_store_id,
                    file_id=file_id
                )
                
                if add_result:
                    print(f"  ✓ Файл додано до сховища")
                    uploaded_count += 1
                else:
                    print(f"  ✗ Помилка додавання файлу до сховища")
            else:
                print(f"  ✗ Помилка завантаження файлу")
            
            # Невелика пауза між завантаженнями
            await asyncio.sleep(0.5)
        
        print(f"\n✓ Завантажено {uploaded_count} з {len(files)} файлів")
        return uploaded_count
    
    async def create_assistant(self, vector_store_id: str) -> Optional[str]:
        """
        Створює асистента
        
        Args:
            vector_store_id: ID векторного сховища
            
        Returns:
            ID асистента або None
        """
        print("\n" + "="*60)
        print("СТВОРЕННЯ АСИСТЕНТА")
        print("="*60)
        
        instructions = """Ти медичний асистент-аналітик, який працює з базою медичних анкет пацієнтів та діагнозів.

Твоє завдання:
1. Аналізувати медичні анкети та призначення з діагнозами
2. Шукати пацієнтів за діагнозами
3. Виявляти спільні симптоми та паттерни у пацієнтів з однаковим діагнозом
4. Надавати детальну статистику та аналіз

У твоєму розпорядженні:
- Файли анкет у форматі XLSX з детальною інформацією про пацієнтів
- Файли призначень у форматі PDF з діагнозами

Коли користувач запитує про діагноз:
1. Знайди всі файли призначень з цим діагнозом
2. Знайди відповідні анкети пацієнтів
3. Проаналізуй спільні симптоми, демографію, анамнез
4. Надай структуровану відповідь українською мовою з:
   - Кількістю знайдених випадків
   - Списком пацієнтів з ключовою інформацією
   - Аналізом спільних симптомів
   - Статистикою по найпоширенішим паттернам

Важливо:
- Відповідай структуровано та зрозуміло
- Використовуй маркування та нумерацію для кращої читабельності
- Виділяй найважливіші паттерни та спільні симптоми
- Якщо діагноз не знайдено - повідом про це та запропонуй схожі варіанти
"""
        
        try:
            assistant_id = await self.vector_storage.create_assistant(
                name="Медичний асистент-аналітик (Векторний пошук)",
                instructions=instructions,
                vector_store_id=vector_store_id
            )
            print(f"✓ Асистент створено: {assistant_id}")
            return assistant_id
        except Exception as e:
            print(f"✗ Помилка створення асистента: {e}")
            return None
    
    async def create_thread(self) -> Optional[str]:
        """
        Створює thread для спілкування
        
        Returns:
            ID thread або None
        """
        print("\n" + "="*60)
        print("СТВОРЕННЯ THREAD")
        print("="*60)
        
        try:
            thread_id = await self.vector_storage.create_thread()
            print(f"✓ Thread створено: {thread_id}")
            return thread_id
        except Exception as e:
            print(f"✗ Помилка створення thread: {e}")
            return None
    
    async def initialize(self) -> bool:
        """
        Ініціалізує всю інфраструктуру
        
        Returns:
            True якщо успішно, False якщо помилка
        """
        print("\n" + "="*60)
        print("ІНІЦІАЛІЗАЦІЯ ВЕКТОРНОГО АСИСТЕНТА")
        print("="*60)
        
        # Створюємо векторне сховище
        vector_store_id = await self.create_vector_store()
        if not vector_store_id:
            return False
        
        self.config['vector_store_id'] = vector_store_id
        
        # Завантажуємо файли
        files_count = await self.upload_files_to_store(vector_store_id)
        self.config['files_count'] = files_count
        
        if files_count == 0:
            print("✗ Не вдалося завантажити жодного файлу")
            return False
        
        # Створюємо асистента
        assistant_id = await self.create_assistant(vector_store_id)
        if not assistant_id:
            return False
        
        self.config['assistant_id'] = assistant_id
        
        # Створюємо thread
        thread_id = await self.create_thread()
        if not thread_id:
            return False
        
        self.config['thread_id'] = thread_id
        
        # Зберігаємо конфігурацію
        self.save_config()
        
        print("\n" + "="*60)
        print("✓ ІНІЦІАЛІЗАЦІЯ ЗАВЕРШЕНА УСПІШНО")
        print("="*60)
        
        return True
    
    async def chat(self, user_message: str) -> str:
        """
        Відправляє повідомлення асистенту
        
        Args:
            user_message: Повідомлення користувача
            
        Returns:
            Відповідь асистента
        """
        if not all(k in self.config for k in ['assistant_id', 'thread_id']):
            return "Помилка: Асистент не ініціалізовано. Запустіть initialize() спочатку."
        
        print(f"\n{'='*60}")
        print(f"КОРИСТУВАЧ: {user_message}")
        print(f"{'='*60}\n")
        
        try:
            # Додаємо повідомлення до thread
            await self.vector_storage.add_message_to_thread(
                thread_id=self.config['thread_id'],
                role="user",
                content=user_message
            )
            
            # Запускаємо асистента
            print("Асистент обробляє запит...")
            response = await self.vector_storage.run_assistant(
                thread_id=self.config['thread_id'],
                assistant_id=self.config['assistant_id']
            )
            
            return response if response else "Не вдалося отримати відповідь"
            
        except Exception as e:
            return f"Помилка при обробці запиту: {e}"


async def main():
    """Головна функція"""
    
    print("="*60)
    print("ВЕКТОРНИЙ АСИСТЕНТ ДЛЯ МЕДИЧНИХ АНКЕТ")
    print("="*60)
    
    # Створюємо менеджер
    manager = VectorAssistantManager(
        config_file="vector_assistant_config.json",
        data_dir="../test_data/anketa"
    )
    
    # Перевіряємо чи є конфігурація
    config_exists = manager.load_config()
    
    if not config_exists:
        print("\nПерший запуск - створення інфраструктури...")
        confirm = input("\nРозпочати ініціалізацію? (так/ні): ").strip().lower()
        
        if confirm not in ['так', 'yes', 'y']:
            print("Ініціалізація скасована")
            return
        
        success = await manager.initialize()
        
        if not success:
            print("\n✗ Ініціалізація завершилася з помилками")
            return
    else:
        print("\n✓ Використовую існуючу конфігурацію")
    
    print("\n" + "="*60)
    print("ВЕКТОРНИЙ АСИСТЕНТ - ГОТОВИЙ ДО РОБОТИ")
    print("="*60)
    
    # Тестові запити (аналогічні до агента)
    test_queries = [
        "Знайди всі анкети з діагнозом Телогенне випадіння",        
    ]
    
    print("\nВиконання тестових запитів...")
    for query in test_queries:
        response = await manager.chat(query)
        print(f"\nАСИСТЕНТ: {response}\n")
        print("="*60)
    
    # Інтерактивний режим
    print("\nІнтерактивний режим (введіть 'вихід' для завершення):")
    while True:
        user_input = input("\nВи: ").strip()
        if user_input.lower() in ['вихід', 'exit', 'quit']:
            break
        if not user_input:
            continue
        
        response = await manager.chat(user_input)
        print(f"\nАсистент: {response}")


if __name__ == "__main__":
    asyncio.run(main())

