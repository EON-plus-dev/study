"""
Скрипт для нормалізації даних з анкет та призначень

Цей скрипт:
1. Читає всі файли анкет (*.xlsx) з директорії test_data/anketa
2. Читає всі файли призначень (*.pdf) з директорії test_data/anketa  
3. Нормалізує та об'єднує дані у JSON формат
4. Створює два файли:
   - ankety.json: всі анкети з деталями пацієнтів
   - diagnoses.json: всі діагнози з призначень та зв'язками з анкетами
"""

import os
import json
import pandas as pd
import pymupdf
import re
from pathlib import Path
from typing import Dict, List, Any, Optional


class DataNormalizer:
    """Клас для нормалізації даних анкет та призначень"""
    
    def __init__(self, base_dir: str = "test_data/anketa"):
        """
        Ініціалізація нормалізатора
        
        Args:
            base_dir: Базова директорія з даними
        """
        self.base_dir = Path(base_dir)
        self.ankety: List[Dict[str, Any]] = []
        self.diagnoses: List[Dict[str, Any]] = []
        self.diagnosis_map: Dict[str, int] = {}
        
    def normalize_column_name(self, col: str) -> str:
        """
        Нормалізує назву колонки для більш зручного використання
        
        Args:
            col: Назва колонки
            
        Returns:
            Нормалізована назва
        """
        # Скорочуємо занадто довгі назви
        mapping = {
            'Дата заповнення анкети': 'дата',
            "Ім'я та прізвище": 'імя',
            'Вкажи свою стать': 'стать',
            'Вік': 'вік',
            'Країна та місто проживання': 'місто',
            'Номер телефону (Telegram, або WhatsApp)': 'телефон',
            'Який твій запит щодо догляду за волоссям та шкірою голови?': 'запит',
            'Яке твоє волосся зараз?': 'тип_волосся',
            'Який твій тип шкіри голови?': 'тип_шкіри',
            'Як часто ти миєш голову?': 'частота_миття',
            'Чи діагностовано (лікарем) в тебе щось з цього переліку?': 'діагнози_лікаря',
            'Де саме локалізуються висипання та/або лущення?': 'локалізація_проблем',
            'Чи турбує твою шкіру голови щось з цього переліку?': 'проблеми_шкіри',
            'Чи є в тебе надмірне (більше ніж звичайно) випадіння волосся?': 'випадіння',
            'Як ти вважаєш що може бути причиною випадіння твого волосся?': 'причина_випадіння',
            'Як давно в тебе почало випадати волосся?': 'тривалість_випадіння',
            'Чи є в тебе порушення менструального циклу?': 'порушення_циклу',
            'Чи приймаєш протизаплідні препарати?': 'приймає_протизаплідні',
            'Коли приймала або приймаєш протизаплідні препарати?': 'протизаплідні_коли',
            'Чи діагностовано в тебе, або чи є хронічний стан:': 'хронічні_захворювання',
            'Чи використовуєш ти стайлінги (засоби для вкладання волосся)?': 'використовує_стайлінг',
            'Які саме засоби ти використовуєш?': 'засоби_стайлінг',
            'Чи використовуєш ти безсульфатний шампунь?': 'безсульфатний_шампунь',
            'Яка довжина твого волосся?': 'довжина_волосся',
            'Чи фарбуєш ти волосся?': 'фарбує_волосся',
            'Якого кольору твоє волосся зараз?': 'колір_волосся',
        }
        
        return mapping.get(col, col)
    
    def extract_data_from_pdf(self, pdf_path: Path) -> Dict[str, Any]:
        """
        Витягує всі дані з PDF файлу призначення
        
        Args:
            pdf_path: Шлях до PDF файлу
            
        Returns:
            Dict з діагнозом, іменем та повним текстом
        """
        result = {
            'діагноз': None,
            'імя_пацієнта': None,
            'повний_текст': None
        }
        
        try:
            doc = pymupdf.open(pdf_path)
            text = doc[0].get_text()
            doc.close()
            
            result['повний_текст'] = text.strip()
            
            # Витягуємо ім'я пацієнта (перше слово перед знаком оклику)
            name_patterns = [
                r'^[\s\n]*(\w+)!',  # "Олександро!"
                r'^\s*([А-ЯІЇЄҐ][а-яіїєґ]+)!',  # Українське ім'я
            ]
            
            for pattern in name_patterns:
                match = re.search(pattern, text, re.MULTILINE)
                if match:
                    result['імя_пацієнта'] = match.group(1).strip()
                    break
            
            # Витягуємо діагноз
            diagnosis_patterns = [
                r'діагностовано:\s*●\s*(.+?)(?:\n|$)',
                r'діагностовано:\s*(.+?)(?:\n|$)',
                r'Діагноз:\s*(.+?)(?:\n|$)',
            ]
            
            for pattern in diagnosis_patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    diagnosis = match.group(1).strip()
                    # Очищаємо від зайвих символів
                    diagnosis = diagnosis.replace('​', '').strip()
                    result['діагноз'] = diagnosis
                    break
            
            return result
            
        except Exception as e:
            print(f"Помилка при читанні {pdf_path}: {e}")
            return result
    
    def read_anketa(self, xlsx_path: Path, anketa_id: int) -> Optional[Dict[str, Any]]:
        """
        Читає анкету з XLSX файлу
        
        Args:
            xlsx_path: Шлях до XLSX файлу
            anketa_id: ID анкети
            
        Returns:
            Словник з даними анкети або None
        """
        try:
            df = pd.read_excel(xlsx_path)
            
            # Беремо перший рядок (анкети мають тільки один рядок даних)
            if len(df) == 0:
                return None
                
            row = df.iloc[0]
            
            # Нормалізуємо дані
            anketa = {
                'id': anketa_id,
                'оригінальний_файл': str(xlsx_path.name)
            }
            
            # Додаємо всі поля з анкети
            for col in df.columns:
                normalized_col = self.normalize_column_name(col)
                value = row[col]
                
                # Конвертуємо NaN в None
                if pd.isna(value):
                    anketa[normalized_col] = None
                else:
                    anketa[normalized_col] = str(value) if not isinstance(value, (int, float, bool)) else value
            
            return anketa
            
        except Exception as e:
            print(f"Помилка при читанні {xlsx_path}: {e}")
            return None
    
    def normalize_diagnosis_name(self, diagnosis: str) -> str:
        """
        Нормалізує назву діагнозу для уніфікації
        
        Args:
            diagnosis: Оригінальна назва діагнозу
            
        Returns:
            Нормалізована назва
        """
        # Видаляємо зайві символи та пробіли
        diagnosis = diagnosis.strip().lower()
        
        # Нормалізуємо варіанти написання
        mappings = {
            'телогенне випадіння волосся': 'Телогенне випадіння волосся',
            'чутлива шкіра голови': 'Чутлива шкіра голови',
            'себорейний дерматит (гострий стан)': 'Себорейний дерматит (гострий стан)',
            'себорейний дерматит (жирний тип)': 'Себорейний дерматит (жирний тип)',
            'себорейний дерматит (сухий тип)': 'Себорейний дерматит (сухий тип)',
            'скорочена фаза росту волосся': 'Скорочена фаза росту волосся',
            'андрогенна алопеція': 'Андрогенна алопеція',
            'себорея': 'Себорея',
        }
        
        # Шукаємо відповідність
        for key, value in mappings.items():
            if key in diagnosis:
                return value
        
        # Якщо не знайдено відповідність, повертаємо з великої літери
        return diagnosis.capitalize()
    
    def process_all_data(self):
        """
        Обробляє всі анкети та призначення з директорії
        """
        print(f"Обробка даних з директорії: {self.base_dir}")
        
        # Перебираємо всі субдиректорії
        subdirs = sorted([d for d in self.base_dir.iterdir() if d.is_dir()], 
                        key=lambda x: int(x.name) if x.name.isdigit() else 0)
        
        for subdir in subdirs:
            anketa_id = int(subdir.name) if subdir.name.isdigit() else 0
            
            # Шукаємо файли анкети та призначення
            anketa_file = list(subdir.glob("Анкета*.xlsx"))
            diagnosis_file = list(subdir.glob("Призначення*.pdf"))
            
            if not anketa_file:
                print(f"Не знайдено анкету в {subdir}")
                continue
            
            # Читаємо анкету
            anketa = self.read_anketa(anketa_file[0], anketa_id)
            if anketa:
                self.ankety.append(anketa)
                
                # Читаємо дані з призначення
                if diagnosis_file:
                    pdf_data = self.extract_data_from_pdf(diagnosis_file[0])
                    
                    if pdf_data['діагноз']:
                        normalized_diagnosis = self.normalize_diagnosis_name(pdf_data['діагноз'])
                        
                        # Додаємо повні дані з призначення
                        diagnosis_entry = {
                            'діагноз': normalized_diagnosis,
                            'оригінальна_назва': pdf_data['діагноз'],
                            'імя_пацієнта': pdf_data['імя_пацієнта'],
                            'повний_текст_призначення': pdf_data['повний_текст'],
                            'id_анкети': anketa_id,
                            'оригінальний_файл': str(diagnosis_file[0].name)
                        }
                        self.diagnoses.append(diagnosis_entry)
                        
                        # Додаємо ім'я в анкету якщо його там немає
                        if anketa and pdf_data['імя_пацієнта'] and not anketa.get('імя'):
                            anketa['імя'] = pdf_data['імя_пацієнта']
                        
                        # Оновлюємо мапу діагнозів
                        if normalized_diagnosis not in self.diagnosis_map:
                            self.diagnosis_map[normalized_diagnosis] = []
                        self.diagnosis_map[normalized_diagnosis].append(anketa_id)
        
        print(f"Оброблено {len(self.ankety)} анкет")
        print(f"Знайдено {len(self.diagnoses)} діагнозів")
        print(f"Унікальних діагнозів: {len(self.diagnosis_map)}")
    
    def save_to_json(self, output_dir: str = "agent/data"):
        """
        Зберігає нормалізовані дані у JSON файли
        
        Args:
            output_dir: Директорія для збереження файлів
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Зберігаємо анкети
        ankety_path = output_path / "ankety.json"
        with open(ankety_path, 'w', encoding='utf-8') as f:
            json.dump(self.ankety, f, ensure_ascii=False, indent=2)
        print(f"Збережено анкети у {ankety_path}")
        
        # Зберігаємо діагнози
        diagnoses_path = output_path / "diagnoses.json"
        with open(diagnoses_path, 'w', encoding='utf-8') as f:
            json.dump(self.diagnoses, f, ensure_ascii=False, indent=2)
        print(f"Збережено діагнози у {diagnoses_path}")
        
        # Зберігаємо мапу діагнозів (для зручності агента)
        diagnosis_map_path = output_path / "diagnosis_map.json"
        diagnosis_map_data = {
            'діагнози': list(self.diagnosis_map.keys()),
            'мапа': self.diagnosis_map,
            'статистика': {
                diagnosis: len(anketa_ids) 
                for diagnosis, anketa_ids in self.diagnosis_map.items()
            }
        }
        with open(diagnosis_map_path, 'w', encoding='utf-8') as f:
            json.dump(diagnosis_map_data, f, ensure_ascii=False, indent=2)
        print(f"Збережено мапу діагнозів у {diagnosis_map_path}")
    
    def print_statistics(self):
        """Виводить статистику по даним"""
        print("\n" + "="*60)
        print("СТАТИСТИКА")
        print("="*60)
        print(f"Загально анкет: {len(self.ankety)}")
        print(f"Загально діагнозів: {len(self.diagnoses)}")
        print(f"\nУнікальні діагнози ({len(self.diagnosis_map)}):")
        for diagnosis, anketa_ids in sorted(self.diagnosis_map.items(), 
                                            key=lambda x: len(x[1]), 
                                            reverse=True):
            print(f"  - {diagnosis}: {len(anketa_ids)} випадків")


def main():
    """Головна функція"""
    print("Початок нормалізації даних...")
    print()
    
    # Створюємо нормалізатор
    normalizer = DataNormalizer(base_dir="../test_data/anketa")
    
    # Обробляємо дані
    normalizer.process_all_data()
    
    # Виводимо статистику
    normalizer.print_statistics()
    
    # Зберігаємо у JSON
    print()
    normalizer.save_to_json(output_dir="data")
    
    print("\nНормалізація завершена!")


if __name__ == "__main__":
    main()

