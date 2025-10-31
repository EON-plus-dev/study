from typing import List, Dict, Any, Optional
import logging
import re
from collections import defaultdict
from langdetect import detect, detect_langs
from langdetect.lang_detect_exception import LangDetectException
from googletrans import Translator
from langdetect.detector_factory import DetectorFactory
from config import config

DetectorFactory.seed = 0

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LanguageDetector:
    """Class for language detection in text"""

    def __init__(self):
        self.translator: Translator = Translator()
        self.language_names: Dict[str, str] = {
            "uk": "Ukrainian", "en": "English", "ru": "Russian",
            "de": "German", "fr": "French", "es": "Spanish",
            "it": "Italian", "pl": "Polish", "cs": "Czech",
            "sk": "Slovak", "hu": "Hungarian", "ro": "Romanian",
            "bg": "Bulgarian", "hr": "Croatian", "sr": "Serbian",
            "sl": "Slovenian", "lt": "Lithuanian", "lv": "Latvian",
            "et": "Estonian", "fi": "Finnish", "sv": "Swedish",
            "da": "Danish", "no": "Norwegian", "nl": "Dutch",
            "pt": "Portuguese", "ca": "Catalan", "eu": "Basque",
            "gl": "Galician", "mt": "Maltese", "ga": "Irish",
            "cy": "Welsh", "is": "Icelandic", "mk": "Macedonian",
            "sq": "Albanian", "el": "Greek", "tr": "Turkish",
            "zh": "Chinese", "ja": "Japanese", "ko": "Korean",
            "hi": "Hindi", "bn": "Bengali", "ur": "Urdu",
            "te": "Telugu", "ta": "Tamil", "mr": "Marathi",
            "gu": "Gujarati", "kn": "Kannada", "ml": "Malayalam",
            "pa": "Punjabi", "or": "Odia", "th": "Thai",
            "vi": "Vietnamese", "id": "Indonesian", "ms": "Malay",
            "tl": "Tagalog", "my": "Burmese", "km": "Khmer",
            "lo": "Lao", "ka": "Georgian", "hy": "Armenian",
            "az": "Azerbaijani", "kk": "Kazakh", "ky": "Kyrgyz",
            "uz": "Uzbek", "tg": "Tajik", "mn": "Mongolian",
            "ne": "Nepali", "si": "Sinhala", "fa": "Persian",
            "ar": "Arabic", "he": "Hebrew", "sw": "Swahili",
            "am": "Amharic", "ha": "Hausa", "yo": "Yoruba",
            "ig": "Igbo", "zu": "Zulu", "af": "Afrikaans",
            "xh": "Xhosa", "st": "Sesotho", "tn": "Tswana",
            "ss": "Swazi", "ve": "Venda", "ts": "Tsonga",
            "nr": "Ndebele", "nso": "Northern Sotho",
            "eo": "Esperanto", "la": "Latin"
        }

    def detect_languages(self, text: str, min_confidence: float = config.min_confidence) -> List[Dict[str, Any]]:
        """Language Detection in Text with Confidence Level"""
        if not text or len(text.strip()) < 10:
            return []

        detected_languages: List[Dict[str, Any]] = []

        try:
            lang_probs: Any = detect_langs(text)
            for lang_prob in lang_probs:
                if lang_prob.prob >= min_confidence:
                    detected_languages.append({
                        'code': lang_prob.lang,
                        'name': self.language_names.get(lang_prob.lang, lang_prob.lang),
                        'confidence': lang_prob.prob,
                        'method': 'primary'
                    })

            if len(detected_languages) == 0 and len(text) < 100:
                for lang_prob in lang_probs:
                    if lang_prob.prob >= 0.3:
                        detected_languages.append({
                            'code': lang_prob.lang,
                            'name': self.language_names.get(lang_prob.lang, lang_prob.lang),
                            'confidence': lang_prob.prob,
                            'method': 'fallback'
                        })
                        break
            asian_patterns: Dict[str, str] = {
                'zh': r'[\u4e00-\u9fff]',
                'ja': r'[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]',
                'ko': r'[\uac00-\ud7af]',
                'th': r'[\u0e00-\u0e7f]',
                'ar': r'[\u0600-\u06ff]',
                'he': r'[\u0590-\u05ff]',
                'hi': r'[\u0900-\u097f]',
                'bn': r'[\u0980-\u09ff]',
                'ta': r'[\u0b80-\u0bff]',
                'te': r'[\u0c00-\u0c7f]',
                'kn': r'[\u0c80-\u0cff]',
                'ml': r'[\u0d00-\u0d7f]',
                'gu': r'[\u0a80-\u0aff]',
                'pa': r'[\u0a00-\u0a7f]',
                'or': r'[\u0b00-\u0b7f]',
                'mr': r'[\u0900-\u097f]',
                'ne': r'[\u0900-\u097f]',
                'si': r'[\u0d80-\u0dff]',
                'my': r'[\u1000-\u109f]',
                'km': r'[\u1780-\u17ff]',
                'lo': r'[\u0e80-\u0eff]',
                'ka': r'[\u10a0-\u10ff]',
                'hy': r'[\u0530-\u058f]',
            }

            for lang_code, pattern in asian_patterns.items():
                if re.search(pattern, text):
                    if not any(lang['code'] == lang_code for lang in detected_languages):
                        char_count: int = len(re.findall(pattern, text))
                        total_chars: int = len(text)
                        confidence: float = min(char_count / total_chars * 2, 0.95)

                        if confidence > 0.1:
                            detected_languages.append({
                                'code': lang_code,
                                'name': self.language_names.get(lang_code, lang_code),
                                'confidence': confidence,
                                'method': 'character_based'
                            })

            return sorted(detected_languages, key=lambda x: x['confidence'], reverse=True)

        except Exception as e:
            logger.warning(f"Language Detection Error: {e}")
            return []

    @staticmethod
    def detect_primary_language(text: str) -> Optional[str]:
        """Main Language Detection of Text"""
        try:
            return detect(text)
        except LangDetectException:
            return None

    def detect_languages_in_chunks(self, text: str, chunk_size: int = config.chunk_size) -> Dict[str, float]:
        """Language Detection in Text Segments for Improved Accuracy"""
        words: List[str] = text.split()
        chunks: List[str] = []

        for i in range(0, len(words), chunk_size):
            chunk: str = ' '.join(words[i:i + chunk_size])
            if len(chunk.strip()) > 50:
                chunks.append(chunk)

        language_counts: defaultdict[str, float] = defaultdict(float)

        for chunk in chunks:
            detected_langs: List[Dict[str, Any]] = self.detect_languages(chunk, min_confidence=config.min_confidence)
            for lang_info in detected_langs:
                language_counts[lang_info['code']] += lang_info['confidence']

        total: float = sum(language_counts.values())
        if total > 0:
            return {lang: count / total for lang, count in language_counts.items()}

        return {}