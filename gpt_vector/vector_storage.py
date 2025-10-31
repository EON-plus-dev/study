#vector_storage.py
import re
from typing import Optional, Dict, Any, Union, List
import asyncio
import os
import aiohttp
from dotenv import load_dotenv
import logging
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

def cleaner(text):
    """
    Видаляє всі символічні посилання у форматі 【...†source】 з заданого тексту.

    Parameters:
    текст (str): Вхідний текст, який необхідно очистити.

    Returns:
    str: Очищений текст без символічних посилань.
    """
    # Регулярний вираз для пошуку патерну 【...†source】
    pattern = r'【[^】]*†source】'

    # Замінюємо знайдені патерни на порожній рядок
    cleaned_text = re.sub(pattern, '', text)

    return cleaned_text

async def retry_request(method, url, headers=None, json=None, data=None,
                        max_attempts=10, backoff_factor=2, **kwargs):
    """
    Виконує HTTP-запит з повторними спробами при мережевих помилках.

    :param method: HTTP-метод (наприклад, "POST", "GET").
    :param url: URL запиту.
    :param headers: Заголовки запиту.
    :param json: JSON-дані для відправки.
    :param data: Дані форми для відправки.
    :param max_attempts: Максимальна кількість спроб.
    :param backoff_factor: Фактор експоненціального збільшення затримки.
    :param kwargs: Інші параметри для session.request().
    :return: JSON-відповідь при успішному запиті.
    :raises Exception: Якщо всі спроби завершилися невдачею.
    """
    delay = 1  # початкова затримка
    for attempt in range(1, max_attempts + 1):
        try:
            async with aiohttp.ClientSession() as session:
                async with session.request(method, url, headers=headers, json=json, data=data, **kwargs) as response:
                    if response.status >= 400:
                        response_text = await response.text()
                        logger.error(f"HTTP error {response.status}: {response_text}")
                        
                        # Обробляємо 502 Bad Gateway як тимчасову помилку
                        if response.status == 502:
                            if attempt < max_attempts:
                                logger.warning(f"HTTP 502 Bad Gateway на спробі {attempt}/{max_attempts}. Повторна спроба через {delay} секунд. URL: {url}")
                                await asyncio.sleep(delay)
                                delay *= backoff_factor
                                continue
                            else:
                                logger.error(f"HTTP 502 Bad Gateway: Всі {max_attempts} спроб вичерпано для URL: {url}")
                                raise Exception(f"HTTP error {response.status}: Всі спроби вичерпано")
                        
                        # Для інших HTTP помилок 4xx/5xx - не робимо повторні спроби
                        raise Exception(f"HTTP error {response.status}")
                    
                    content_type = response.headers.get('Content-Type', '')
                    if 'application/json' not in content_type:
                        response_text = await response.text()
                        logger.error(f"Unexpected content type: {content_type}, Response: {response_text}")
                        raise Exception(f"Unexpected content type: {content_type}")

                    return await response.json()
        except (aiohttp.ClientConnectorError, aiohttp.ClientError, asyncio.TimeoutError) as e:
            logger.warning(f"Спроба {attempt} з {max_attempts} зазнала невдачі: {e}. Повторна спроба через {delay} секунд.")
            if attempt < max_attempts:
                await asyncio.sleep(delay)
                delay *= backoff_factor
            else:
                raise Exception(f"Всі {max_attempts} спроби завершилися невдачею для {url}")
    
    raise Exception(f"Всі {max_attempts} спроби завершилися невдачею для {url}")


class VectorStorage:
    """
    Клас для роботи з векторним сховищем OpenAI та асистентами.

    Забезпечує функціонал для:
    - Створення та управління векторними сховищами
    - Завантаження та управління файлами
    - Створення та управління асистентами
    - Роботи з потоками повідомлень
    """

    def __init__(self) -> None:
        """Ініціалізує об'єкт VectorStorage з налаштуваннями API OpenAI."""
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY не знайдено в змінних середовища")

        self.api_key: str = OPENAI_API_KEY
        self.assistant_headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "OpenAI-Beta": "assistants=v2",
        }
        # Модель асистента можна задати через змінну середовища
        self.default_assistant_model: str = "gpt-4.1"

    async def create_vector_store(self, name: str) -> Union[Dict[str, Any], bool]:
        """
        Створює нове векторне сховище з повторними спробами у разі виникнення мережевих помилок.

        Args:
            name: Назва векторного сховища

        Returns:
            Dict з інформацією про створене сховище або False у випадку помилки
        """
        payload = {"name": name}
        url = "https://api.openai.com/v1/vector_stores"

        try:
            response_json = await retry_request(
                method="POST",
                url=url,
                headers=self.assistant_headers,
                json=payload,
                max_attempts=10,  # Збільшено кількість спроб для більшої надійності
                backoff_factor=2  # Фактор експоненціального збільшення затримки
            )
            if "error" in response_json:
                print(f"Error creating vector store: {response_json}")
                return False
            return response_json
        except Exception as e:
            print(f"Failed to create vector store after multiple attempts: {e}")
            return False

    async def upload_file_to_openai(
            self,
            file_bytes: bytes,
            file_name: str
    ) -> Union[Dict[str, Any], bool]:
        """
        Завантажує файл до OpenAI з повторними спробами у разі виникнення мережевих помилок.

        Args:
            file_bytes: Байти файлу
            file_name: Ім'я файлу

        Returns:
            Dict з інформацією про завантажений файл або False у випадку помилки
        """
        headers = {"Authorization": f"Bearer {self.api_key}"}
        data = aiohttp.FormData()
        data.add_field("purpose", "assistants")
        data.add_field("file", file_bytes, filename=file_name)

        url = "https://api.openai.com/v1/files"

        try:
            response_json = await retry_request(
                method="POST",
                url=url,
                headers=headers,
                data=data,
                max_attempts=10,  # кількість спроб можна налаштувати
                backoff_factor=2  # фактор збільшення затримки між спробами
            )
            if "error" in response_json:
                print(f"Error uploading file: {response_json}")
                return False
            return response_json
        except aiohttp.ClientResponseError as e:
            logger.error(f"HTTP error response: {e.status} - {e.message}")
            return False

        except Exception as e:
            logger.error(f"Failed to upload file after multiple attempts: {e}")
            return False

    async def add_file_to_vector_store(
            self,
            vector_store_id: str,
            file_id: str
    ) -> Union[Dict[str, Any], bool]:
        """
        Додає файл до векторного сховища з повторними спробами у разі помилки.
        """
        payload = {"file_id": file_id}
        url = f"https://api.openai.com/v1/vector_stores/{vector_store_id}/files"
        try:
            response_json = await retry_request(
                method="POST",
                url=url,
                headers=self.assistant_headers,
                json=payload
            )
            if "error" in response_json:
                print(f"Error adding file to vector store: {response_json}")
                return False
            return response_json
        except Exception as e:
            print(f"Failed to add file after multiple attempts: {e}")
            return False

    async def delete_file(
            self,
            vector_store_id: str,
            file_id: str
    ) -> Union[Dict[str, Any], bool]:
        """
        Видаляє файл з векторного сховища з повторними спробами у разі виникнення мережевих помилок.

        Args:
            vector_store_id: ID векторного сховища
            file_id: ID файлу

        Returns:
            Dict з результатом операції або False у випадку помилки
        """
        url = f"https://api.openai.com/v1/vector_stores/{vector_store_id}/files/{file_id}"

        try:
            response_json = await retry_request(
                method="DELETE",
                url=url,
                headers=self.assistant_headers,
                max_attempts=10,
                backoff_factor=2
            )
            if "error" in response_json:
                logger.error(f"Error deleting file {file_id} from vector store {vector_store_id}: {response_json}")
                return False
            if not response_json.get("deleted", False):
                logger.error(f"File {file_id} was not marked as deleted: {response_json}")
                return False
            logger.info(f"Successfully deleted file {file_id} from vector store {vector_store_id}: {response_json}")
            return response_json
        except Exception as e:
            logger.error(f"Failed to delete file {file_id} after multiple attempts: {e}")
            return False

    async def create_assistant(
            self,
            name: str,
            instructions: str,
            vector_store_id: str
    ) -> str:
        """
        Створює нового асистента з доступом до векторного сховища з повторними спробами.

        Args:
            name: Ім'я асистента
            instructions: Інструкції для асистента
            vector_store_id: ID векторного сховища

        Returns:
            ID створеного асистента

        Raises:
            Exception: Якщо створення асистента не вдалося після всіх спроб
        """
        url = "https://api.openai.com/v1/assistants"
        payload = {
            "name": name,
            "instructions": instructions,
            "model": self.default_assistant_model,
            "tools": [{"type": "file_search"}],
            "tool_resources": {
                "file_search": {
                    "vector_store_ids": [vector_store_id]
                }
            }
        }

        try:
            response_json = await retry_request(
                method="POST",
                url=url,
                headers=self.assistant_headers,
                json=payload,
                max_attempts=10,  # Налаштовувана кількість спроб
                backoff_factor=2  # Фактор експоненціальної затримки між спробами
            )
            if "error" in response_json:
                raise Exception(f"Error creating assistant: {response_json}")
            print("Assistant created:", response_json)
            return response_json["id"]
        except Exception as e:
            raise Exception(f"Failed to create assistant: {e}")

    async def update_assistant_model(
            self,
            assistant_id: str,
            model: Optional[str] = None
    ) -> Dict[str, Any]:
        """Оновлює модель асистента (поле model)."""
        url = f"https://api.openai.com/v1/assistants/{assistant_id}"
        data = {"model": model or self.default_assistant_model}

        try:
            response_json = await retry_request(
                method="POST",
                url=url,
                headers=self.assistant_headers,
                json=data,
                max_attempts=10,
                backoff_factor=2
            )
            if "error" in response_json:
                raise Exception(f"Error updating assistant model: {response_json['error']}")
            return response_json
        except Exception as e:
            raise Exception(f"Error updating assistant model: {e}")

    async def get_assistant(self, assistant_id: str) -> Union[Dict[str, Any], bool]:
        """Повертає деталі асистента за ID."""
        url = f"https://api.openai.com/v1/assistants/{assistant_id}"
        try:
            response_json = await retry_request(
                method="GET",
                url=url,
                headers=self.assistant_headers,
            )
            if "error" in response_json:
                logger.error(f"Error retrieving assistant {assistant_id}: {response_json}")
                return False
            return response_json
        except Exception as e:
            logger.error(f"Failed to retrieve assistant {assistant_id}: {e}")
            return False

    async def update_assistant(
            self,
            assistant_id: str,
            vector_store_id: str
    ) -> Dict[str, Any]:
        """
        Оновлює налаштування асистента з повторними спробами у разі виникнення мережевих помилок.

        Args:
            assistant_id: ID асистента
            vector_store_id: ID векторного сховища

        Returns:
            Dict з оновленими налаштуваннями

        Raises:
            Exception: Якщо оновлення не вдалося після всіх спроб
        """
        url = f"https://api.openai.com/v1/assistants/{assistant_id}"
        data = {
            "tool_resources": {
                "file_search": {
                    "vector_store_ids": [vector_store_id]
                }
            }
        }

        try:
            response_json = await retry_request(
                method="POST",
                url=url,
                headers=self.assistant_headers,
                json=data,
                max_attempts=10,  # Настроювані параметри повторних спроб
                backoff_factor=2
            )
            return response_json
        except Exception as e:
            raise Exception(f"Error updating assistant: {e}")

    async def create_thread(self) -> str:
        """
        Створює новий потік повідомлень з повторними спробами у разі виникнення мережевих помилок.

        Returns:
            ID створеного потоку

        Raises:
            Exception: Якщо створення потоку не вдалося після всіх спроб
        """
        url = "https://api.openai.com/v1/threads"

        try:
            response_json = await retry_request(
                method="POST",
                url=url,
                headers=self.assistant_headers,
                json={},  # порожнє тіло запиту
                max_attempts=10,  # налаштовувана кількість спроб
                backoff_factor=2  # фактор експоненціального збільшення затримки
            )
            print("Thread created:", response_json)
            return response_json["id"]
        except Exception as e:
            raise Exception(f"Failed to create thread: {e}")

    async def update_thread(
            self,
            thread_id: str,
            vector_store_id: str
    ) -> Dict[str, Any]:
        """
        Оновлює налаштування потоку з повторними спробами у разі виникнення мережевих помилок.

        Args:
            thread_id: ID потоку
            vector_store_id: ID векторного сховища

        Returns:
            Dict з оновленими налаштуваннями

        Raises:
            Exception: Якщо оновлення не вдалося після всіх спроб
        """
        url = f"https://api.openai.com/v1/threads/{thread_id}"
        data = {
            "tool_resources": {
                "file_search": {
                    "vector_store_ids": [vector_store_id]
                }
            }
        }

        try:
            response_json = await retry_request(
                method="POST",
                url=url,
                headers=self.assistant_headers,
                json=data,
                max_attempts=10,  # налаштуйте за потребою
                backoff_factor=2
            )
            return response_json
        except Exception as e:
            raise Exception(f"Error updating thread: {e}")

    async def add_message_to_thread(
            self,
            thread_id: str,
            role: str,
            content: str
    ) -> Dict[str, Any]:
        """
        Додає повідомлення до потоку з повторними спробами у разі виникнення мережевих помилок.

        Args:
            thread_id: ID потоку
            role: Роль відправника ('user' або 'assistant')
            content: Текст повідомлення

        Returns:
            Dict з інформацією про додане повідомлення

        Raises:
            Exception: Якщо додавання повідомлення не вдалося після всіх спроб
        """
        url = f"https://api.openai.com/v1/threads/{thread_id}/messages"
        payload = {
            "role": role,
            "content": content
        }

        try:
            response_json = await retry_request(
                method="POST",
                url=url,
                headers=self.assistant_headers,
                json=payload,
                max_attempts=10,  # Збільшено кількість спроб для більшої надійності
                backoff_factor=2  # Фактор експоненціальної затримки між спробами
            )
            return response_json
        except Exception as e:
            raise Exception(f"Failed to add message: {e}")

    async def run_assistant(
            self,
            thread_id: str,
            assistant_id: str
    ) -> Optional[str]:
        """
        Запускає асистента для обробки потоку повідомлень.

        Args:
            thread_id: ID потоку
            assistant_id: ID асистента

        Returns:
            Текст відповіді асистента або None у випадку помилки

        Raises:
            Exception: Якщо запуск асистента не вдався
        """
        url = f"https://api.openai.com/v1/threads/{thread_id}/runs"
        payload = {"assistant_id": assistant_id}

        async with aiohttp.ClientSession() as session:
            async with session.post(url, headers=self.assistant_headers, json=payload) as response:
                if response.status == 200:
                    data = await response.json()
                    print("Run created:", data)
                    await self.check_run_status(session=session, thread_id=thread_id, run_id=data["id"])
                    return await self.get_assistant_response(session=session, thread_id=thread_id)
                else:
                    error = await response.text()
                    raise Exception(f"Failed to run assistant: {error}")

    async def check_run_status(
            self,
            session: aiohttp.ClientSession,
            thread_id: str,
            run_id: str,
            max_attempts: int = 50,
            interval: int = 5
    ) -> Dict[str, Any]:
        """
        Перевіряє статус виконання запиту асистента.

        Args:
            session: Сесія aiohttp
            thread_id: ID потоку
            run_id: ID запуску
            max_attempts: Максимальна кількість спроб перевірки
            interval: Інтервал між спробами в секундах

        Returns:
            Dict зі статусом виконання

        Raises:
            TimeoutError: Якщо перевищено час очікування
            Exception: Якщо виникла помилка при перевірці статусу
        """
        url = f"https://api.openai.com/v1/threads/{thread_id}/runs/{run_id}"
        for attempt in range(max_attempts):
            async with session.get(url, headers=self.assistant_headers) as response:
                if response.status == 200:
                    data = await response.json()
                    print(f"Run status: {data['status']}")

                    if data["status"] == "completed":
                        return data
                    elif data["status"] in ["failed", "cancelled"]:
                        raise Exception(f"Run failed or cancelled: {data}")
                else:
                    error = await response.text()
                    raise Exception(f"Failed to check run status: {error}")

            await asyncio.sleep(interval)
        raise TimeoutError("Run did not complete within the allowed time.")

    async def get_assistant_response(
            self,
            session: aiohttp.ClientSession,
            thread_id: str
    ) -> str:
        """
        Отримує відповідь асистента з потоку повідомлень.

        Args:
            session: Сесія aiohttp
            thread_id: ID потоку

        Returns:
            Текст відповіді асистента

        Raises:
            Exception: Якщо не вдалося отримати повідомлення
        """
        url = f"https://api.openai.com/v1/threads/{thread_id}/messages"
        async with session.get(url, headers=self.assistant_headers) as response:
            if response.status == 200:
                data = await response.json()
                print("Messages:", data)

                # Пошук відповіді асистента
                for message in data["data"]:
                    if message["role"] == "assistant":
                        for part in message["content"]:
                            if part["type"] == "text":
                                return cleaner(part["text"]["value"])

                return "Відповідь асистента не знайдена."
            else:
                error = await response.text()
                raise Exception(f"Failed to retrieve messages: {error}")

    async def list_files(
            self,
            vector_store_id: str
    ) -> Union[Dict[str, Any], bool]:
        """
        Повертає список всіх файлів у зазначеному векторному сховищі з повторними спробами при мережевих помилках.

        Args:
            vector_store_id: ID векторного сховища

        Returns:
            Dict з інформацією про файли або False у випадку помилки
        """
        url = f"https://api.openai.com/v1/vector_stores/{vector_store_id}/files"

        try:
            response_json = await retry_request(
                method="GET",
                url=url,
                headers=self.assistant_headers,
                max_attempts=10,      # Кількість повторних спроб
                backoff_factor=2     # Фактор збільшення затримки між спробами
            )
            if "error" in response_json:
                print(f"Error listing files: {response_json}")
                return False
            return response_json
        except Exception as e:
            print(f"Failed to list files after multiple attempts: {e}")
            return False

    async def list_assistants(self) -> Union[Dict[str, Any], bool]:
        """
        Повертає список всіх створених асистентів з повторними спробами при мережевих помилках.

        Returns:
            Dict з інформацією про асистентів або False у випадку помилки
        """
        url = "https://api.openai.com/v1/assistants"

        try:
            response_json = await retry_request(
                method="GET",
                url=url,
                headers=self.assistant_headers,
                max_attempts=10,
                backoff_factor=2
            )
            if "error" in response_json:
                print(f"Error listing assistants: {response_json}")
                return False
            return response_json
        except Exception as e:
            print(f"Failed to list assistants after multiple attempts: {e}")
            return False

    async def list_threads(self) -> Union[Dict[str, Any], bool]:
        """
        Повертає список всіх створених потоків з повторними спробами при мережевих помилках.

        Returns:
            Dict з інформацією про потоки або False у випадку помилки
        """
        url = "https://api.openai.com/v1/threads"

        try:
            response_json = await retry_request(
                method="GET",
                url=url,
                headers=self.assistant_headers,
                max_attempts=10,
                backoff_factor=2
            )
            if "error" in response_json:
                print(f"Error listing threads: {response_json}")
                return False
            return response_json
        except Exception as e:
            print(f"Failed to list threads after multiple attempts: {e}")
            return False

    async def list_assistants_for_store(
            self,
            vector_store_id: str
    ) -> Union[Dict[str, Any], bool]:
        """
        Повертає список асистентів, прив'язаних до зазначеного векторного сховища.

        Args:
            vector_store_id: ID векторного сховища

        Returns:
            Dict з інформацією про відфільтрованих асистентів або False у випадку помилки
        """
        # Отримуємо усіх асистентів
        assistants_response = await self.list_assistants()
        if not assistants_response or "data" not in assistants_response:
            print("Не вдалося отримати список асистентів або він порожній.")
            return False

        # Фільтруємо асистентів за vector_store_id
        filtered_assistants = []
        for assistant in assistants_response["data"]:
            # Перевіряємо у tool_resources наявність file_search та відповідного vector_store_id
            tool_resources = assistant.get("tool_resources", {})
            file_search = tool_resources.get("file_search", {})
            store_ids = file_search.get("vector_store_ids", [])

            if vector_store_id in store_ids:
                filtered_assistants.append(assistant)

        return {"data": filtered_assistants}

    async def delete_assistant(
            self,
            assistant_id: str
    ) -> Union[Dict[str, Any], bool]:
        """
        Видаляє асистента з повторними спробами при мережевих помилках.

        Args:
            assistant_id: ID асистента, якого потрібно видалити

        Returns:
            Dict з результатом операції або False у випадку помилки
        """
        url = f"https://api.openai.com/v1/assistants/{assistant_id}"

        try:
            response_json = await retry_request(
                method="DELETE",
                url=url,
                headers=self.assistant_headers,
                max_attempts=10,      # Кількість повторних спроб
                backoff_factor=2     # Фактор збільшення затримки між спробами
            )
            if "error" in response_json:
                print(f"Error deleting assistant: {response_json}")
                return False
            return response_json
        except Exception as e:
            print(f"Failed to delete assistant after multiple attempts: {e}")
            return False

    async def update_assistant_instructions(
            self,
            assistant_id: str,
            vector_store_id: str,
            instructions: str
    ) -> Dict[str, Any]:
        """
        Оновлює налаштування асистента, включаючи інструкції.

        Args:
            assistant_id: ID асистента
            vector_store_id: ID векторного сховища
            instructions: Нові інструкції для асистента

        Returns:
            Dict з оновленими налаштуваннями

        Raises:
            Exception: Якщо оновлення не вдалося після всіх спроб
        """
        url = f"https://api.openai.com/v1/assistants/{assistant_id}"
        data = {
            "instructions": instructions,
            "tool_resources": {
                "file_search": {
                    "vector_store_ids": [vector_store_id]
                }
            }
        }

        try:
            response_json = await retry_request(
                method="POST",
                url=url,
                headers=self.assistant_headers,
                json=data,
                max_attempts=10,
                backoff_factor=2
            )
            if "error" in response_json:
                raise Exception(f"Error updating assistant: {response_json['error']}")
            return response_json
        except Exception as e:
            raise Exception(f"Error updating assistant: {e}")

    async def get_structured_file_list(
            self,
            vector_store_id: str
    ) -> Dict[str, Any]:
        """
        Отримує структурований список файлів у векторному сховищі.
        
        Args:
            vector_store_id: ID векторного сховища
            
        Returns:
            Структурований словник з інформацією про файли
        """
        files_response = await self.list_files(vector_store_id)
        
        if not files_response or not isinstance(files_response, dict):
            return {"error": "Failed to retrieve files", "files": []}
        
        files_data = files_response.get('data', [])
        
        # Структуруємо дані файлів
        structured_files = []
        for file_info in files_data:
            # Конвертуємо timestamp в читабельний формат
            created_at = file_info.get('created_at', 0)
            created_date = datetime.fromtimestamp(created_at, tz=timezone.utc)
            
            structured_file = {
                "id": file_info.get('id'),
                "filename": file_info.get('filename', 'Unknown'),
                "size_bytes": file_info.get('usage_bytes', 0),
                "created_at": created_date.isoformat(),
                "created_at_utc": created_at,
                "status": file_info.get('status', 'unknown'),
                "size_mb": round(file_info.get('usage_bytes', 0) / (1024 * 1024), 2)
            }
            structured_files.append(structured_file)
        
        # Сортуємо за датою створення (новіші спочатку)
        structured_files.sort(key=lambda x: x['created_at_utc'], reverse=True)
        
        return {
            "total_files": len(structured_files),
            "total_size_mb": sum(f['size_mb'] for f in structured_files),
            "files": structured_files,
            "vector_store_id": vector_store_id
        }

    async def enhanced_file_search(
            self,
            vector_store_id: str,
            query: str,
            max_results: int = 50,
            search_strategies: List[str] = None
    ) -> Dict[str, Any]:
        """
        Покращений пошук файлів з множинними стратегіями.
        
        Args:
            vector_store_id: ID векторного сховища
            query: Пошуковий запит
            max_results: Максимальна кількість результатів
            search_strategies: Список стратегій пошуку
            
        Returns:
            Результати пошуку з метаданими
        """
        if search_strategies is None:
            search_strategies = ['exact', 'semantic', 'date_range', 'keyword_variations']
        
        all_results = []
        
        for strategy in search_strategies:
            try:
                if strategy == 'exact':
                    # Точний пошук
                    results = await self.search_vector_store(
                        vector_store_id=vector_store_id,
                        query=query,
                        limit=max_results
                    )
                    all_results.extend(results)
                
                elif strategy == 'semantic':
                    # Семантичний пошук з розширеним запитом
                    expanded_query = f"{query} related content context"
                    results = await self.search_vector_store(
                        vector_store_id=vector_store_id,
                        query=expanded_query,
                        limit=max_results
                    )
                    all_results.extend(results)
                
                elif strategy == 'date_range':
                    # Пошук за датами (якщо запит містить дату)
                    if any(word in query.lower() for word in ['2025', '2024', '2023', 'today', 'yesterday', 'date']):
                        date_query = f"{query} date time timestamp"
                        results = await self.search_vector_store(
                            vector_store_id=vector_store_id,
                            query=date_query,
                            limit=max_results
                        )
                        all_results.extend(results)
                
                elif strategy == 'keyword_variations':
                    # Пошук з варіаціями ключових слів
                    words = query.split()
                    if len(words) > 1:
                        for i in range(len(words)):
                            variation = ' '.join(words[:i+1])
                            results = await self.search_vector_store(
                                vector_store_id=vector_store_id,
                                query=variation,
                                limit=max_results // 2
                            )
                            all_results.extend(results)
                
            except Exception as e:
                logger.error(f"Error in search strategy {strategy}: {e}")
                continue
        
        # Видаляємо дублікати та обмежуємо результат
        unique_results = []
        seen_ids = set()
        
        for result in all_results:
            # Створюємо унікальний ID на основі file_id та content
            file_id = result.get('file_id', '')
            content = result.get('content', [])
            
            # Якщо content є списком, беремо перший елемент
            if isinstance(content, list) and content:
                content_text = content[0].get('text', '') if isinstance(content[0], dict) else str(content[0])
            else:
                content_text = str(content)
            
            # Створюємо унікальний ID
            result_id = f"{file_id}_{content_text[:50]}"
            
            if result_id not in seen_ids:
                seen_ids.add(result_id)
                unique_results.append(result)
        
        # Обмежуємо кількість результатів
        unique_results = unique_results[:max_results]
        
        return {
            "query": query,
            "total_results": len(unique_results),
            "search_strategies_used": list(search_strategies),  # Конвертуємо в список
            "results": unique_results,
            "vector_store_id": vector_store_id
        }

    async def dual_search_with_verification(
            self,
            vector_store_id: str,
            query: str,
            max_results: int = 50
    ) -> Dict[str, Any]:
        """
        Подвійний пошук з автоматичним уточненням для знаходження всіх типів контенту.
        
        Args:
            vector_store_id: ID векторного сховища
            query: Пошуковий запит
            max_results: Максимальна кількість результатів
            
        Returns:
            Результати подвійного пошуку з метаданими
        """
        try:
            # ПЕРШИЙ ПОШУК: Основний пошук
            logger.info(f"Перший пошук для запиту: {query}")
            first_search_results = await self.enhanced_file_search(
                vector_store_id=vector_store_id,
                query=query,
                max_results=max_results,
                search_strategies=['exact', 'semantic', 'date_range', 'keyword_variations']
            )
            
            # ДРУГИЙ ПОШУК: Пошук файлів-вкладень та мінімального тексту
            logger.info(f"Другий пошук для файлів-вкладень: {query}")
            
            # Формуємо додаткові пошукові терміни для файлів
            file_search_terms = [
                "Файл:", "CV", "PDF", "document", "report", "звіт", "резюме", "фінансовий",
                "summary", "attachment", "вкладення", "файл"
            ]
            
            # Додаємо дату, якщо вона є в запиті
            date_str = None
            if any(word in query.lower() for word in ['2025', '2024', '2023', '2022', '2021']):
                # Витягуємо дату з запиту
                import re
                date_match = re.search(r'\d{4}-\d{2}-\d{2}', query)
                if date_match:
                    date_str = date_match.group()
                    file_search_terms.extend([date_str, f"{date_str}T"])
            
            # Додаємо імена користувачів, якщо знайдені в першому пошуку
            first_results = first_search_results.get('results', [])
            usernames_found = set()
            for result in first_results:
                content = result.get('content', [])
                # Якщо content є списком, беремо текст
                if isinstance(content, list) and content:
                    content_text = content[0].get('text', '') if isinstance(content[0], dict) else str(content[0])
                else:
                    content_text = str(content)
                
                # Шукаємо імена користувачів у форматі [date] username:
                import re
                username_matches = re.findall(r'\] (\w+):', content_text)
                usernames_found.update(username_matches)
            
            # Додаємо знайдені імена до пошуку файлів
            file_search_terms.extend(list(usernames_found))
            
            # ТРЕТІЙ ПОШУК: Критичний пошук за таймстемпами (НОВЕ!)
            timestamp_search_results = []
            if date_str:
                logger.info(f"Третій пошук за таймстемпами для дати: {date_str}")
                
                # Формуємо варіації таймстемпів для пошуку (динамічно від date_str)
                timestamp_patterns = [
                    f"{date_str}T",  # YYYY-MM-DDT
                    f"{date_str} ",  # YYYY-MM-DD
                    f"{date_str}[",  # YYYY-MM-DD[
                    f"[{date_str}",  # [YYYY-MM-DD
                ]
                
                # Додаємо часові діапазони для повного дня
                for hour in range(24):
                    timestamp_patterns.append(f"{date_str}T{hour:02d}:")
                
                # Виконуємо пошук за кожним таймстемпом
                for pattern in timestamp_patterns[:10]:  # Обмежуємо кількість
                    try:
                        results = await self.search_vector_store(
                            vector_store_id=vector_store_id,
                            query=pattern,
                            limit=max_results // 3
                        )
                        timestamp_search_results.extend(results)
                    except Exception as e:
                        logger.warning(f"Помилка пошуку за таймстемпом '{pattern}': {e}")
                        continue
            
            # Виконуємо другий пошук з термінами для файлів
            second_search_results = []
            for term in file_search_terms[:10]:  # Обмежуємо кількість термінів
                try:
                    results = await self.search_vector_store(
                        vector_store_id=vector_store_id,
                        query=term,
                        limit=max_results // 2
                    )
                    second_search_results.extend(results)
                except Exception as e:
                    logger.warning(f"Помилка пошуку для терміну '{term}': {e}")
                    continue
            
            # Видаляємо дублікати з другого та третього пошуку
            unique_second_results = []
            seen_ids = set()
            for result in second_search_results + timestamp_search_results:
                # Створюємо унікальний ID
                file_id = result.get('file_id', '')
                content = result.get('content', [])
                if isinstance(content, list) and content:
                    content_text = content[0].get('text', '') if isinstance(content[0], dict) else str(content[0])
                else:
                    content_text = str(content)
                result_id = f"{file_id}_{content_text[:50]}"
                
                if result_id not in seen_ids:
                    seen_ids.add(result_id)
                    unique_second_results.append(result)
            
            # Порівнюємо результати
            first_result_ids = set()
            for r in first_results:
                file_id = r.get('file_id', '')
                content = r.get('content', [])
                if isinstance(content, list) and content:
                    content_text = content[0].get('text', '') if isinstance(content[0], dict) else str(content[0])
                else:
                    content_text = str(content)
                result_id = f"{file_id}_{content_text[:50]}"
                first_result_ids.add(result_id)
            
            additional_results = []
            for result in unique_second_results:
                file_id = result.get('file_id', '')
                content = result.get('content', [])
                if isinstance(content, list) and content:
                    content_text = content[0].get('text', '') if isinstance(content[0], dict) else str(content[0])
                else:
                    content_text = str(content)
                result_id = f"{file_id}_{content_text[:50]}"
                
                if result_id not in first_result_ids:
                    additional_results.append(result)
            
            # Об'єднуємо результати
            all_results = first_results + additional_results
            
            # Аналізуємо результати за таймстемпами
            timestamp_analysis = {}
            if date_str:
                for result in all_results:
                    content = result.get('content', [])
                    # Якщо content є списком, беремо текст
                    if isinstance(content, list) and content:
                        content_text = content[0].get('text', '') if isinstance(content[0], dict) else str(content[0])
                    else:
                        content_text = str(content)
                    
                    # Шукаємо таймстемпи у форматі [YYYY-MM-DDTHH:MM:SS]
                    import re
                    timestamp_matches = re.findall(r'\[(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})\]', content_text)
                    for timestamp in timestamp_matches:
                        if timestamp.startswith(date_str):
                            if timestamp not in timestamp_analysis:
                                timestamp_analysis[timestamp] = []
                            timestamp_analysis[timestamp].append(result)
            
            return {
                "query": query,
                "first_search": {
                    "total_results": len(first_results),
                    "search_strategies": first_search_results.get('search_strategies_used', []),
                    "results": first_results
                },
                "second_search": {
                    "search_terms": file_search_terms[:10],
                    "additional_results": len(additional_results),
                    "results": additional_results
                },
                "timestamp_search": {
                    "date_searched": date_str,
                    "patterns_used": timestamp_patterns[:10] if date_str else [],
                    "timestamp_analysis": timestamp_analysis,
                    "unique_timestamps_found": len(timestamp_analysis)
                },
                "combined_results": {
                    "total_results": len(all_results),
                    "has_additional_content": len(additional_results) > 0,
                    "results": all_results,
                    "timestamp_coverage": f"Знайдено {len(timestamp_analysis)} унікальних таймстемпів за {date_str}" if date_str else "Дата не вказана"
                },
                "vector_store_id": vector_store_id
            }
            
        except Exception as e:
            logger.error(f"Помилка подвійного пошуку: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            return {
                "error": str(e),
                "query": query,
                "vector_store_id": vector_store_id
            }

    async def run_assistant_with_dual_search(
            self,
            thread_id: str,
            assistant_id: str,
            user_query: str
    ) -> str:
        """
        Запускає асистента з потрійним пошуком та автоматичним уточненням.
        
        Args:
            thread_id: ID потоку
            assistant_id: ID асистента
            user_query: Запит користувача
            
        Returns:
            Відповідь асистента з уточненням
        """
        try:
            # Додаємо запит користувача + жорстке правило стилю відповіді (без преамбул і само-коментарів)
            style_guardrail = (
                "Відповідай одразу суттю, без преамбул на кшталт 'ось коротко', 'людською мовою', 'я знайшов', "
                "'виконав пошук' тощо. Не описуй власні кроки, не згадуй інструкції чи пошукові стратегії. "
                "Просто дай відповідь за змістом запиту."
            )
            await self.add_message_to_thread(thread_id=thread_id, role="user", content=style_guardrail)
            await self.add_message_to_thread(thread_id=thread_id, role="user", content=user_query)
            
            # Запускаємо перший пошук
            logger.info("Запуск першого пошуку...")
            run_result = await self.run_assistant(thread_id=thread_id, assistant_id=assistant_id)
            
            # Отримуємо першу відповідь
            async with aiohttp.ClientSession() as session:
                first_response = await self.get_assistant_response(session=session, thread_id=thread_id)
                
                # Формуємо уточнення для другого пошуку
                verification_prompt = f"""
                ВАЖЛИВЕ УТОЧНЕННЯ: Виконай додатковий пошук для знаходження:
                1. Файлів-вкладень (CV, PDF, документи)
                2. Повідомлень з мінімальним текстом, але важливим контентом
                3. Звітів та резюме
                4. Будь-якого контенту, який міг бути пропущений у першому пошуку
                
                Оригінальний запит: "{user_query}"
                
                Перевір, чи включив ти ВСІ знайдені повідомлення у відповідь, включаючи файли-вкладення.
                Якщо знайдеш додатковий контент - включи його у відповідь природно, без технічних термінів.
                Пам'ятай: відповідай без преамбул і само-коментарів, одразу по суті; не описуй власні кроки.
                """
                
                # Додаємо уточнення
                await self.add_message_to_thread(thread_id=thread_id, role="user", content=verification_prompt)
                
                # Запускаємо другий пошук
                logger.info("Запуск другого пошуку...")
                second_run_result = await self.run_assistant(thread_id=thread_id, assistant_id=assistant_id)
                
                # Отримуємо другу відповідь
                second_response = await self.get_assistant_response(session=session, thread_id=thread_id)
                
                # Формуємо уточнення для третього пошуку (за таймстемпами)
                timestamp_verification_prompt = f"""
                КРИТИЧНЕ УТОЧНЕННЯ: Виконай пошук за таймстемпами для гарантованого знаходження ВСІХ повідомлень:
                
                1. ВСІ повідомлення з унікальними таймстемпами МАЮТЬ бути включені у звіт
                2. Таймстемпи є абсолютним доказом активності і МАЮТЬ бути повідомлені
                3. Шукай за патернами таймстемпів: "YYYY-MM-DDT", "YYYY-MM-DD ", "[YYYY-MM-DD"
                4. Включи повідомлення навіть якщо вони містять тільки файли або мінімальний текст
                5. Покриття таймстемпів важливіше за тип контенту
                
                Оригінальний запит: "{user_query}"
                
                Перевір, чи знайшов ти ВСІ унікальні таймстемпи за вказану дату.
                Якщо знайдеш додаткові повідомлення за таймстемпами - включи їх природно, без технічних термінів.
                Пам'ятай: відповідай без преамбул і само-коментарів, одразу по суті; не описуй власні кроки.
                """
                
                # Додаємо уточнення для третього пошуку
                await self.add_message_to_thread(thread_id=thread_id, role="user", content=timestamp_verification_prompt)
                
                # Запускаємо третій пошук
                logger.info("Запуск третього пошуку (за таймстемпами)...")
                third_run_result = await self.run_assistant(thread_id=thread_id, assistant_id=assistant_id)
                
                # Отримуємо фінальну відповідь
                final_response = await self.get_assistant_response(session=session, thread_id=thread_id)
            
            return final_response
            
        except Exception as e:
            logger.error(f"Помилка потрійного пошуку з асистентом: {e}")
            # Fallback до звичайного пошуку
            return await self.run_assistant(thread_id=thread_id, assistant_id=assistant_id)

    async def wait_for_run_completion(
            self,
            thread_id: str,
            run_id: str,
            max_attempts: int = 50,
            interval: int = 5
    ) -> Dict[str, Any]:
        """
        Очікує завершення виконання запиту асистента.

        Args:
            thread_id: ID потоку
            run_id: ID запуску
            max_attempts: Максимальна кількість спроб перевірки
            interval: Інтервал між спробами в секундах

        Returns:
            Dict зі статусом виконання

        Raises:
            TimeoutError: Якщо перевищено час очікування
            Exception: Якщо виникла помилка при перевірці статусу
        """
        url = f"https://api.openai.com/v1/threads/{thread_id}/runs/{run_id}"
        
        async with aiohttp.ClientSession() as session:
            for attempt in range(max_attempts):
                async with session.get(url, headers=self.assistant_headers) as response:
                    if response.status == 200:
                        data = await response.json()
                        print(f"Run status: {data['status']}")

                        if data["status"] == "completed":
                            return data
                        elif data["status"] in ["failed", "cancelled"]:
                            raise Exception(f"Run failed or cancelled: {data}")
                        elif data["status"] == "requires_action":
                            # Обробка випадку, коли потрібна дія (наприклад, tool calls)
                            print("Run requires action, waiting for completion...")
                    else:
                        error = await response.text()
                        raise Exception(f"Failed to check run status: {error}")

                await asyncio.sleep(interval)
            raise TimeoutError("Run did not complete within the allowed time.")

    async def get_thread_messages(
            self,
            thread_id: str,
            limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Отримує повідомлення з потоку.

        Args:
            thread_id: ID потоку
            limit: Максимальна кількість повідомлень

        Returns:
            Список повідомлень
        """
        url = f"https://api.openai.com/v1/threads/{thread_id}/messages?limit={limit}"
        
        async with aiohttp.ClientSession() as session:
            async with session.get(url, headers=self.assistant_headers) as response:
                if response.status == 200:
                    data = await response.json()
                    return data.get("data", [])
                else:
                    error = await response.text()
                    raise Exception(f"Failed to get thread messages: {error}")

    async def search_vector_store(
            self,
            vector_store_id: str,
            query: str,
            limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Пошук у векторному сховищі.
        
        Args:
            vector_store_id: ID векторного сховища
            query: Пошуковий запит
            limit: Максимальна кількість результатів
            
        Returns:
            Список результатів пошуку
        """
        try:
            url = f"https://api.openai.com/v1/vector_stores/{vector_store_id}/search"
            payload = {
                "query": query
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.post(url, headers=self.assistant_headers, json=payload) as response:
                    if response.status == 200:
                        data = await response.json()
                        results = data.get("data", [])
                        logger.debug(f"Search results: {results[:2]}")  # Логуємо перші 2 результати
                        # Обмежуємо результат на стороні клієнта
                        return results[:limit]
                    else:
                        error = await response.text()
                        logger.error(f"Помилка пошуку: {error}")
                        return []
                        
        except Exception as e:
            logger.error(f"Помилка пошуку у векторному сховищі: {e}")
            return []


async def main():
    vector_storage = VectorStorage()

    thread_id = await vector_storage.create_thread()
    print(f"Thread ID: {thread_id}")


if __name__ == "__main__":
    asyncio.run(main())