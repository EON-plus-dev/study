"""
Агент з використанням OpenAI Function Calls для роботи з медичними анкетами

Цей агент використовує структуровані дані та function calls для:
1. Пошуку анкет за діагнозом
2. Аналізу спільних симптомів у пацієнтів з однаковим діагнозом
3. Виведення статистики по діагнозах

На відміну від векторного асистента, агент працює з нормалізованими даними
та використовує детерміністичні функції для пошуку та аналізу.
"""

import os
import json
import asyncio
import aiohttp
from typing import List, Dict, Any, Optional
from pathlib import Path
from dotenv import load_dotenv
from collections import Counter

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


class MedicalAgent:
    """Агент для роботи з медичними анкетами через OpenAI Function Calls"""
    
    def __init__(self, data_dir: str = "data"):
        """
        Ініціалізація агента
        
        Args:
            data_dir: Директорія з нормалізованими даними
        """
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY не знайдено в змінних середовища")
        
        self.api_key = OPENAI_API_KEY
        self.data_dir = Path(data_dir)
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        
        # Завантажуємо дані
        self.ankety = self._load_json("ankety.json")
        self.diagnoses = self._load_json("diagnoses.json")
        self.diagnosis_map = self._load_json("diagnosis_map.json")
        
        print(f"Завантажено {len(self.ankety)} анкет")
        print(f"Завантажено {len(self.diagnoses)} діагнозів")
        print(f"Доступні діагнози: {len(self.diagnosis_map.get('діагнози', []))}")
    
    def _load_json(self, filename: str) -> Dict[str, Any]:
        """Завантажує JSON файл"""
        filepath = self.data_dir / filename
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Файл {filepath} не знайдено")
            return {}
    
    def filter_by_diagnosis(self, diagnosis_query: str) -> Dict[str, Any]:
        """
        Функція для фільтрації анкет за діагнозом
        
        Args:
            diagnosis_query: Запит з назвою діагнозу (може бути неповним)
            
        Returns:
            Словник з результатами пошуку
        """
        print(f"[FUNCTION CALL] filter_by_diagnosis('{diagnosis_query}')")
        
        # Нормалізуємо запит
        query_lower = diagnosis_query.lower().strip()
        
        # Шукаємо відповідні діагнози
        matched_diagnoses = []
        diagnosis_map = self.diagnosis_map.get('мапа', {})
        
        for diagnosis_name in diagnosis_map.keys():
            if query_lower in diagnosis_name.lower():
                matched_diagnoses.append(diagnosis_name)
        
        if not matched_diagnoses:
            return {
                "знайдено": False,
                "повідомлення": f"Діагноз '{diagnosis_query}' не знайдено в базі даних",
                "доступні_діагнози": self.diagnosis_map.get('діагнози', [])
            }
        
        # Збираємо інформацію по знайдених діагнозах
        results = []
        for diagnosis_name in matched_diagnoses:
            anketa_ids = diagnosis_map[diagnosis_name]
            results.append({
                "діагноз": diagnosis_name,
                "кількість_випадків": len(anketa_ids),
                "id_анкет": anketa_ids
            })
        
        return {
            "знайдено": True,
            "кількість_діагнозів": len(matched_diagnoses),
            "результати": results
        }
    
    def get_anketa_by_id(self, anketa_id: int) -> Dict[str, Any]:
        """
        Функція для отримання повної інформації по анкеті та призначенню
        
        Args:
            anketa_id: ID анкети
            
        Returns:
            Словник з даними анкети та призначення
        """
        print(f"[FUNCTION CALL] get_anketa_by_id({anketa_id})")
        
        # Шукаємо анкету
        anketa = None
        for a in self.ankety:
            if a.get('id') == anketa_id:
                anketa = a
                break
        
        if not anketa:
            return {
                "знайдено": False,
                "повідомлення": f"Анкету з ID {anketa_id} не знайдено"
            }
        
        # Шукаємо відповідне призначення
        diagnosis_data = None
        for diag in self.diagnoses:
            if diag.get('id_анкети') == anketa_id:
                diagnosis_data = diag
                break
        
        result = {
            "знайдено": True,
            "анкета": anketa
        }
        
        # Додаємо дані з призначення якщо є
        if diagnosis_data:
            result["призначення"] = {
                "діагноз": diagnosis_data.get('діагноз'),
                "імя_пацієнта": diagnosis_data.get('імя_пацієнта'),
                # Повний текст не додаємо щоб не перевантажувати відповідь
            }
            
            # Якщо в анкеті немає імені, але є в призначенні - додаємо
            if not anketa.get('імя') and diagnosis_data.get('імя_пацієнта'):
                result["анкета"]['імя'] = diagnosis_data.get('імя_пацієнта')
        
        return result
    
    def analyze_common_symptoms(self, diagnosis_name: str) -> Dict[str, Any]:
        """
        Функція для аналізу спільних симптомів у пацієнтів з однаковим діагнозом
        
        Args:
            diagnosis_name: Назва діагнозу
            
        Returns:
            Словник з аналізом спільних симптомів
        """
        print(f"[FUNCTION CALL] analyze_common_symptoms('{diagnosis_name}')")
        
        # Отримуємо ID анкет з цим діагнозом
        diagnosis_map = self.diagnosis_map.get('мапа', {})
        
        # Шукаємо відповідний діагноз
        matched_diagnosis = None
        for diag in diagnosis_map.keys():
            if diagnosis_name.lower() in diag.lower() or diag.lower() in diagnosis_name.lower():
                matched_diagnosis = diag
                break
        
        if not matched_diagnosis:
            return {
                "знайдено": False,
                "повідомлення": f"Діагноз '{diagnosis_name}' не знайдено"
            }
        
        anketa_ids = diagnosis_map[matched_diagnosis]
        
        # Збираємо дані з анкет
        ankety_data = []
        for anketa in self.ankety:
            if anketa.get('id') in anketa_ids:
                ankety_data.append(anketa)
        
        if not ankety_data:
            return {
                "знайдено": False,
                "повідомлення": "Не знайдено анкет з цим діагнозом"
            }
        
        # Аналізуємо спільні поля
        analysis = {
            "діагноз": matched_diagnosis,
            "кількість_пацієнтів": len(ankety_data),
            "спільні_симптоми": {},
            "демографія": {},
            "анамнез": {}
        }
        
        # Аналізуємо ключові поля
        key_fields = [
            'проблеми_шкіри',
            'причина_випадіння',
            'хронічні_захворювання',
            'тип_шкіри',
            'випадіння',
            'частота_миття',
            'тривалість_випадіння',
            'порушення_циклу',
            'стать',
            'вік'
        ]
        
        for field in key_fields:
            values = []
            for anketa in ankety_data:
                value = anketa.get(field)
                if value and value != 'None' and str(value).lower() != 'nan':
                    values.append(str(value))
            
            if values:
                # Рахуємо частоту
                counter = Counter(values)
                
                if field in ['стать', 'вік', 'тип_шкіри', 'частота_миття']:
                    analysis['демографія'][field] = dict(counter)
                elif field in ['тривалість_випадіння', 'порушення_циклу']:
                    analysis['анамнез'][field] = dict(counter)
                else:
                    analysis['спільні_симптоми'][field] = dict(counter)
        
        # Знаходимо найпоширеніші симптоми
        common_patterns = []
        for field, values in analysis['спільні_симптоми'].items():
            if values:
                most_common = max(values.items(), key=lambda x: x[1])
                percentage = (most_common[1] / len(ankety_data)) * 100
                if percentage >= 30:  # Якщо симптом є у >= 30% пацієнтів
                    common_patterns.append({
                        "поле": field,
                        "значення": most_common[0],
                        "частота": most_common[1],
                        "відсоток": round(percentage, 1)
                    })
        
        analysis['найпоширеніші_паттерни'] = sorted(
            common_patterns, 
            key=lambda x: x['відсоток'], 
            reverse=True
        )
        
        return {
            "знайдено": True,
            "аналіз": analysis
        }
    
    def get_available_functions(self) -> List[Dict[str, Any]]:
        """
        Повертає список доступних функцій для OpenAI Function Calls
        
        Returns:
            Список описів функцій у форматі OpenAI
        """
        # Отримуємо список всіх діагнозів для підказки
        available_diagnoses = self.diagnosis_map.get('діагнози', [])
        
        return [
            {
                "type": "function",
                "function": {
                    "name": "filter_by_diagnosis",
                    "description": f"""Шукає анкети пацієнтів за діагнозом. 
                    Якщо користувач надає неповну назву діагнозу, функція знайде всі відповідні варіанти.
                    
                    Доступні діагнози в базі даних:
                    {', '.join(available_diagnoses)}
                    
                    Приклади використання:
                    - "Телогенне" знайде "Телогенне випадіння волосся"
                    - "Себорейний" знайде всі варіанти себорейного дерматиту
                    - "дерматит" знайде всі дерматити
                    """,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "diagnosis_query": {
                                "type": "string",
                                "description": "Назва діагнозу або його частина для пошуку"
                            }
                        },
                        "required": ["diagnosis_query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_anketa_by_id",
                    "description": "Отримує повну інформацію про анкету пацієнта за її ID. Використовуй після filter_by_diagnosis для отримання деталей.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "anketa_id": {
                                "type": "integer",
                                "description": "ID анкети (отримується з filter_by_diagnosis)"
                            }
                        },
                        "required": ["anketa_id"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "analyze_common_symptoms",
                    "description": """Аналізує спільні симптоми та паттерни у пацієнтів з однаковим діагнозом.
                    Повертає статистику по найпоширенішим симптомам, демографії та анамнезу.
                    Використовуй після filter_by_diagnosis для глибокого аналізу.""",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "diagnosis_name": {
                                "type": "string",
                                "description": "Повна назва діагнозу (отримується з filter_by_diagnosis)"
                            }
                        },
                        "required": ["diagnosis_name"]
                    }
                }
            }
        ]
    
    def execute_function(self, function_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """
        Виконує викликану функцію
        
        Args:
            function_name: Назва функції
            arguments: Аргументи функції
            
        Returns:
            Результат виконання функції
        """
        if function_name == "filter_by_diagnosis":
            return self.filter_by_diagnosis(arguments.get("diagnosis_query", ""))
        elif function_name == "get_anketa_by_id":
            return self.get_anketa_by_id(arguments.get("anketa_id", 0))
        elif function_name == "analyze_common_symptoms":
            return self.analyze_common_symptoms(arguments.get("diagnosis_name", ""))
        else:
            return {"помилка": f"Невідома функція: {function_name}"}
    
    async def chat(self, user_message: str, max_iterations: int = 10) -> str:
        """
        Відправляє повідомлення агенту та обробляє function calls
        
        Args:
            user_message: Повідомлення користувача
            max_iterations: Максимальна кількість ітерацій для обробки function calls
            
        Returns:
            Відповідь агента
        """
        print(f"\n{'='*60}")
        print(f"КОРИСТУВАЧ: {user_message}")
        print(f"{'='*60}\n")
        
        # Системна інструкція
        available_diagnoses = self.diagnosis_map.get('діагнози', [])
        system_message = f"""Ти медичний агент-аналітик, який працює з базою даних анкет пацієнтів.

У тебе є доступ до {len(self.ankety)} анкет та {len(self.diagnoses)} діагнозів.

Доступні діагнози в базі знань:
{chr(10).join(f'- {d}' for d in available_diagnoses)}

Твої завдання:
1. Розпізнати запит користувача про діагноз (навіть якщо назва неповна)
2. Використати функцію filter_by_diagnosis для пошуку анкет
3. Якщо потрібно - отримати детальну інформацію через get_anketa_by_id
4. Провести аналіз спільних симптомів через analyze_common_symptoms
5. Надати користувачу чітку, структуровану відповідь українською мовою

КРИТИЧНО ВАЖЛИВО - Інтелектуальна обробка даних:
- Поле "місто" може містити різні формати: "Місто, Країна" або "Країна, Місто" або тільки "Місто"
- ЗАВЖДИ аналізуй структуру даних перед виводом
- Якщо користувач запитує конкретний формат (наприклад "Ім'я - Місто - Країна"), ОБОВ'ЯЗКОВО:
  * Розпарси дані з поля "місто" 
  * Визнач що є місто, а що країна (Київ, Валенсія, Малага = міста; Україна, Іспанія = країни)
  * Виведи у ТОЧНО тому форматі що запитав користувач
- НЕ копіюй дані "як є" - обробляй їх розумно!
- Якщо дані неповні (наприклад тільки місто без країни), спробуй логічно доповнити або вкажи що дані неповні

Важливо:
- Якщо користувач надає неповну назву діагнозу (наприклад "Телогенне випадіння"), знайди повну назву у списку діагнозів та використай її
- Завжди показуй статистику: скільки знайдено випадків
- Виділяй найважливіші спільні симптоми та паттерни
- Відповідай структуровано та зрозуміло
- ДУМАЙ перед тим як виводити дані - не будь "дурним копіювальником"!
"""
        
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message}
        ]
        
        iteration = 0
        
        async with aiohttp.ClientSession() as session:
            while iteration < max_iterations:
                iteration += 1
                print(f"[Ітерація {iteration}]")
                
                # Відправляємо запит до OpenAI
                payload = {
                    "model": "gpt-5-mini-2025-08-07",
                    "messages": messages,
                    "tools": self.get_available_functions(),
                    "tool_choice": "auto"
                }
                
                async with session.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers=self.headers,
                    json=payload
                ) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        raise Exception(f"OpenAI API error: {error_text}")
                    
                    data = await response.json()
                    message = data["choices"][0]["message"]
                    
                    # Додаємо відповідь асистента до історії
                    messages.append(message)
                    
                    # Перевіряємо чи є виклики функцій
                    if message.get("tool_calls"):
                        # Обробляємо кожен виклик функції
                        for tool_call in message["tool_calls"]:
                            function_name = tool_call["function"]["name"]
                            arguments = json.loads(tool_call["function"]["arguments"])
                            
                            # Виконуємо функцію
                            result = self.execute_function(function_name, arguments)
                            
                            # Додаємо результат до історії
                            messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call["id"],
                                "content": json.dumps(result, ensure_ascii=False)
                            })
                        
                        # Продовжуємо цикл для обробки результатів функцій
                        continue
                    
                    # Якщо немає викликів функцій - повертаємо відповідь
                    return message.get("content", "Вибачте, не можу відповісти")
        
        return "Досягнуто максимальну кількість ітерацій"


async def main():
    """Головна функція для тестування агента"""
    
    print("Ініціалізація агента...")
    agent = MedicalAgent(data_dir="data")
    
    print("\n" + "="*60)
    print("АГЕНТ З FUNCTION CALLS - ГОТОВИЙ ДО РОБОТИ")
    print("="*60)
    
    # Тестові запити
    test_queries = [
        "Знайди всі анкети з діагнозом Телогенне випадіння",        
    ]
    
    for query in test_queries:
        response = await agent.chat(query)
        print(f"\nАГЕНТ: {response}\n")
        print("="*60)
    
    # Інтерактивний режим
    print("\nІнтерактивний режим (введіть 'вихід' для завершення):")
    while True:
        user_input = input("\nВи: ").strip()
        if user_input.lower() in ['вихід', 'exit', 'quit']:
            break
        if not user_input:
            continue
        
        response = await agent.chat(user_input)
        print(f"\nАгент: {response}")


if __name__ == "__main__":
    asyncio.run(main())

