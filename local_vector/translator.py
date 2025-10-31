import asyncio
from typing import List, Dict, Optional
import logging
from langdetect import detect, detect_langs
from langdetect.lang_detect_exception import LangDetectException
from googletrans import Translator
from langdetect.detector_factory import DetectorFactory

DetectorFactory.seed = 0

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MultilingualTranslator:
    """Class for Translating Queries into Various Languages"""

    def __init__(self):
        self.translator: Translator = Translator()
        self.cache: Dict[str, str] = {}
        self.language_groups: Dict[str, List[str]] = {
            'slavic': ['uk', 'ru', 'pl', 'cs', 'sk', 'bg', 'hr', 'sr', 'sl'],
            'romance': ['es', 'fr', 'it', 'pt', 'ro', 'ca'],
            'germanic': ['en', 'de', 'nl', 'sv', 'da', 'no'],
            'asian': ['zh', 'ja', 'ko', 'th', 'vi', 'hi', 'bn'],
            'arabic': ['ar', 'fa', 'ur'],
            'african': ['sw', 'am', 'ha', 'yo', 'zu', 'af']
        }

    async def translate_query(self, query: str, target_languages: List[str],
                              prioritize_groups: bool = True) -> Dict[str, str]:
        """Translating the Query into Target Languages"""
        translations: Dict[str, str] = {'original': query}

        try:
            source_lang: str = detect(query)
        except LangDetectException:
            source_lang: str = 'en'

        if prioritize_groups:
            source_group: Optional[str] = self._get_language_group(source_lang)
            if source_group:
                same_group_langs: List[str] = [lang for lang in target_languages
                                    if lang in self.language_groups[source_group]]
                other_langs: List[str] = [lang for lang in target_languages
                               if lang not in self.language_groups[source_group]]
                target_languages: List[str] = same_group_langs + other_langs

        for target_lang in target_languages:
            if target_lang == source_lang:
                translations[target_lang] = query
                continue

            translated: str = await self._translate_with_fallback(query, source_lang, target_lang)
            translations[target_lang] = translated

        return translations

    def _get_language_group(self, lang_code: str) -> Optional[str]:
        """Language Group Identification"""
        for group, languages in self.language_groups.items():
            if lang_code in languages:
                return group
        return None

    async def _translate_with_fallback(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translation with Fallback Options"""
        cache_key: str = f"{text}:{source_lang}:{target_lang}"

        if cache_key in self.cache:
            return self.cache[cache_key]

        try:
            loop: asyncio.AbstractEventLoop = asyncio.get_event_loop()
            translated: str = await loop.run_in_executor(
                None,
                lambda: self.translator.translate(text, src=source_lang, dest=target_lang).text
            )

            self.cache[cache_key] = translated
            return translated

        except Exception as e:
            logger.warning(f"Direct Translation Error {source_lang}->{target_lang}: {e}")

            if source_lang != 'en' and target_lang != 'en':
                try:
                    # Спочатку на англійську
                    to_english: str = await loop.run_in_executor(
                        None,
                        lambda: self.translator.translate(text, src=source_lang, dest='en').text
                    )

                    final_translation: str = await loop.run_in_executor(
                        None,
                        lambda: self.translator.translate(to_english, src='en', dest=target_lang).text
                    )

                    self.cache[cache_key] = final_translation
                    return final_translation

                except Exception as e2:
                    logger.warning(f"Translation Error via English: {e2}")

            return text
