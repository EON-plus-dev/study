"""
Скрипт для швидкого порівняння двох підходів

Запускає однакові запити для обох підходів та порівнює результати
"""

import asyncio
import sys
from pathlib import Path
import time
from datetime import datetime

# Додаємо шляхи до модулів
sys.path.insert(0, str(Path(__file__).parent / "agent"))
sys.path.insert(0, str(Path(__file__).parent / "gpt_vector"))

from agent import MedicalAgent
from vector_assistant import VectorAssistantManager


class ResultsLogger:
    """Клас для логування результатів порівняння"""
    
    def __init__(self):
        self.results_dir = Path("results")
        self.results_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.report_file = self.results_dir / f"comparison_{timestamp}.md"
        
        self.report_content = []
        self.start_time = datetime.now()
    
    def add_header(self):
        """Додає заголовок звіту"""
        header = f"""# 📊 Звіт порівняння підходів

**Дата**: {self.start_time.strftime("%Y-%m-%d %H:%M:%S")}  
**Файл**: `{self.report_file.name}`

---

"""
        self.report_content.append(header)
    
    def add_section(self, title: str, content: str):
        """Додає секцію до звіту"""
        section = f"""## {title}

{content}

---

"""
        self.report_content.append(section)
    
    def add_comparison(self, query: str, agent_result: dict, vector_result: dict):
        """Додає результати порівняння запиту"""
        
        comparison = f"""### Запит: "{query}"

#### 📊 Агент з Function Calls

**Час виконання**: {agent_result.get('time', 0):.2f} секунд

**Відповідь**:
```
{agent_result.get('response', 'Помилка виконання')}
```

#### 🔍 Векторний асистент

**Час виконання**: {vector_result.get('time', 0):.2f} секунд

**Відповідь**:
```
{vector_result.get('response', 'Помилка виконання')}
```

#### 📈 Порівняння

| Метрика | Агент (Function Calls) | Векторний асистент | Різниця |
|---------|----------------------|-------------------|---------|
| Час виконання | {agent_result.get('time', 0):.2f}с | {vector_result.get('time', 0):.2f}с | {abs(agent_result.get('time', 0) - vector_result.get('time', 0)):.2f}с |
| Статус | {'✅ Успіх' if agent_result.get('response') else '❌ Помилка'} | {'✅ Успіх' if vector_result.get('response') else '❌ Помилка'} | - |

"""
        
        if agent_result.get('time', 0) < vector_result.get('time', 0):
            comparison += f"\n🏆 **Переможець за швидкістю**: Агент з Function Calls (швидше на {vector_result.get('time', 0) - agent_result.get('time', 0):.2f}с)\n"
        else:
            comparison += f"\n🏆 **Переможець за швидкістю**: Векторний асистент (швидше на {agent_result.get('time', 0) - vector_result.get('time', 0):.2f}с)\n"
        
        comparison += "\n---\n\n"
        self.report_content.append(comparison)
    
    def add_summary(self, total_queries: int, agent_total_time: float, vector_total_time: float):
        """Додає підсумок"""
        summary = f"""## 🎯 Загальний підсумок

**Всього запитів**: {total_queries}

**Загальний час виконання**:
- Агент з Function Calls: {agent_total_time:.2f} секунд
- Векторний асистент: {vector_total_time:.2f} секунд

**Середній час на запит**:
- Агент з Function Calls: {agent_total_time / total_queries if total_queries > 0 else 0:.2f} секунд
- Векторний асистент: {vector_total_time / total_queries if total_queries > 0 else 0:.2f} секунд

**Висновки**:

"""
        
        if agent_total_time < vector_total_time:
            summary += f"""
✅ **Агент з Function Calls** виявився швидшим на {vector_total_time - agent_total_time:.2f} секунд ({((vector_total_time - agent_total_time) / vector_total_time * 100):.1f}%)

**Причини**:
- Детерміністичний пошук у структурованих даних
- Немає overhead векторного пошуку
- Пряме звернення до JSON

**Рекомендації**:
- Для структурованих даних використовуйте Function Calls
- Для критичної точності використовуйте Function Calls
- Для швидкості використовуйте Function Calls
"""
        else:
            summary += f"""
✅ **Векторний асистент** виявився швидшим на {agent_total_time - vector_total_time:.2f} секунд ({((agent_total_time - vector_total_time) / agent_total_time * 100):.1f}%)

**Причини**:
- Оптимізований векторний пошук
- Паралельна обробка
- Ефективне кешування

**Рекомендації**:
- Для неструктурованих даних використовуйте Vector Store
- Для семантичного пошуку використовуйте Vector Store
- Для гнучкості використовуйте Vector Store
"""
        
        summary += f"""

---

**Згенеровано**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
**Тривалість тестування**: {(datetime.now() - self.start_time).total_seconds():.1f} секунд
"""
        
        self.report_content.append(summary)
    
    def save(self):
        """Зберігає звіт у файл"""
        with open(self.report_file, 'w', encoding='utf-8') as f:
            f.write(''.join(self.report_content))
        
        return self.report_file


async def compare():
    """Порівнює два підходи"""
    
    # Ініціалізуємо логер результатів
    logger = ResultsLogger()
    logger.add_header()
    
    print("="*80)
    print(" ПОРІВНЯННЯ ПІДХОДІВ: ВЕКТОРНИЙ АСИСТЕНТ vs АГЕНТ З FUNCTION CALLS")
    print("="*80)
    print(f"\n📝 Результати будуть збережені у: {logger.report_file}\n")
    
    # Тестові запити
    test_queries = [
        "Знайди всі анкети з діагнозом Телогенне випадіння",        
    ]
    
    # Ініціалізація агента з function calls
    print("\n[1/2] Ініціалізація Агента з Function Calls...")
    try:
        agent = MedicalAgent(data_dir="agent/data")
        agent_ready = True
        print("✓ Агент готовий")
    except Exception as e:
        print(f"✗ Помилка ініціалізації агента: {e}")
        print("\nСпочатку запустіть нормалізацію даних:")
        print("  cd agent && python normalize_data.py")
        agent_ready = False
    
    # Ініціалізація векторного асистента
    print("\n[2/2] Ініціалізація Векторного асистента...")
    try:
        vector_manager = VectorAssistantManager(
            config_file="gpt_vector/vector_assistant_config.json",
            data_dir="test_data/anketa"
        )
        
        config_exists = vector_manager.load_config()
        if not config_exists:
            print("\n⚠️  Векторний асистент не ініціалізовано")
            print("Запустіть спочатку: cd gpt_vector && python vector_assistant.py")
            vector_ready = False
        else:
            vector_ready = True
            print("✓ Векторний асистент готовий")
    except Exception as e:
        print(f"✗ Помилка ініціалізації векторного асистента: {e}")
        vector_ready = False
    
    if not (agent_ready and vector_ready):
        print("\n" + "="*80)
        print("Не всі компоненти готові. Завершення.")
        print("="*80)
        return
    
    # Виконуємо порівняння
    print("\n" + "="*80)
    print(" ВИКОНАННЯ ТЕСТОВИХ ЗАПИТІВ")
    print("="*80)
    
    # Лічильники для підсумку
    total_agent_time = 0
    total_vector_time = 0
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*80}")
        print(f"ЗАПИТ {i}/{len(test_queries)}: {query}")
        print(f"{'='*80}")
        
        # Агент з Function Calls
        print("\n" + "─"*80)
        print("📊 АГЕНТ З FUNCTION CALLS")
        print("─"*80)
        
        start_time = time.time()
        agent_result = {}
        try:
            agent_response = await agent.chat(query)
            agent_time = time.time() - start_time
            total_agent_time += agent_time
            
            agent_result = {'response': agent_response, 'time': agent_time}
            
            print(f"\n⏱️  Час виконання: {agent_time:.2f}с")
            print(f"\n{agent_response}")
        except Exception as e:
            agent_time = time.time() - start_time
            agent_result = {'response': None, 'time': agent_time, 'error': str(e)}
            print(f"✗ Помилка: {e}")
        
        print("\n" + "─"*80)
        
        # Векторний асистент
        print("\n" + "─"*80)
        print("🔍 ВЕКТОРНИЙ АСИСТЕНТ")
        print("─"*80)
        
        start_time = time.time()
        vector_result = {}
        try:
            vector_response = await vector_manager.chat(query)
            vector_time = time.time() - start_time
            total_vector_time += vector_time
            
            vector_result = {'response': vector_response, 'time': vector_time}
            
            print(f"\n⏱️  Час виконання: {vector_time:.2f}с")
            print(f"\n{vector_response}")
        except Exception as e:
            vector_time = time.time() - start_time
            vector_result = {'response': None, 'time': vector_time, 'error': str(e)}
            print(f"✗ Помилка: {e}")
        
        print("\n" + "─"*80)
        
        # Порівняння
        if agent_result.get('response') and vector_result.get('response'):
            print("\n" + "─"*80)
            print("📈 ПОРІВНЯННЯ")
            print("─"*80)
            print(f"Агент (Function Calls): {agent_result['time']:.2f}с")
            print(f"Векторний асистент:     {vector_result['time']:.2f}с")
            
            if agent_result['time'] < vector_result['time']:
                print(f"✓ Агент швидше на {vector_result['time'] - agent_result['time']:.2f}с")
            else:
                print(f"✓ Векторний асистент швидше на {agent_result['time'] - vector_result['time']:.2f}с")
        
        # Логуємо результати запиту
        logger.add_comparison(query, agent_result, vector_result)
        
        print("\n" + "="*80)
        
        # Пауза між запитами
        if i < len(test_queries):
            print("\nПауза 2 секунди перед наступним запитом...\n")
            await asyncio.sleep(2)
    
    # Додаємо підсумок до звіту
    logger.add_summary(len(test_queries), total_agent_time, total_vector_time)
    
    # Зберігаємо звіт
    report_file = logger.save()
    
    print("\n" + "="*80)
    print(" ПОРІВНЯННЯ ЗАВЕРШЕНО")
    print("="*80)
    print("\nВисновки:")
    print("1. Агент з Function Calls - детерміністичний, точний, швидкий")
    print("2. Векторний асистент - гнучкий, працює з неструктурованими даними")
    print(f"\n📝 ДЕТАЛЬНИЙ ЗВІТ ЗБЕРЕЖЕНО: {report_file}")
    print(f"   Розмір файлу: {report_file.stat().st_size / 1024:.1f} KB")
    print("\nТакож дивіться README.md для теоретичного аналізу")
    print("="*80)


if __name__ == "__main__":
    asyncio.run(compare())

