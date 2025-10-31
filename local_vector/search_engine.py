# search_engine.py
import numpy as np
from typing import List, Dict, Any, Optional, Set, Tuple, Callable
from pathlib import Path
import logging
import re
from collections import defaultdict
import spacy
from spacy.cli import download
import time
import subprocess
import sys
import itertools
from langdetect.detector_factory import DetectorFactory
from vector_storage import VectorStorage
from config import config

DetectorFactory.seed = 0

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorSearching:
    """Vector Search"""

    def __init__(self, *args, **kwargs):
        self.vector_storage = VectorStorage.get_instance(*args, **kwargs)
        model_name: str = config.model_name
        self.nlp: spacy.Language = self._load_or_install_model(model_name)

    # Властивості для делегування до vector_storage
    @property
    def metadata(self):
        return self.vector_storage.metadata

    @property
    def index(self):
        return self.vector_storage.index

    @property
    def db_manager(self):
        return self.vector_storage.db_manager

    @property
    def translator(self):
        return self.vector_storage.translator

    # Делегування методів
    def get_available_languages(self) -> Dict[str, int]:
        return self.vector_storage.get_available_languages()

    async def _encode_texts_async(self, texts: List[str]) -> np.ndarray:
        return await self.vector_storage._encode_texts_async(texts)

    async def _search_by_language(self, query: str, language_code: str, k: int = config.k) -> List[Dict[str, Any]]:
        return await self.vector_storage._search_by_language(query, language_code, k)

    def _deduplicate_results(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return self.vector_storage._deduplicate_results(results)

    def _load_or_install_model(self, model_name: str):
        """Loads the model or installs it if absent"""

        try:
            nlp: spacy.Language = spacy.load(model_name)
            return nlp
        except OSError:
            logger.warning(f"Model `{model_name}` not found. Starting installation...")

        installation_methods: List[Tuple[str, Callable]] = [
            ("spacy.cli.download", self._install_via_cli),
            ("subprocess", self._install_via_subprocess)
        ]

        for method_name, install_func in installation_methods:
            try:
                install_func(model_name)
                time.sleep(2)
                nlp: spacy.Language = spacy.load(model_name)
                logger.info(f"Model `{model_name}` successfully installed and loaded")
                return nlp

            except Exception as e:
                logger.warning(f"Failed to install via {method_name}: {e}")
                continue
        raise Exception(f"Critical error: model {model_name} is unavailable")

    def _install_via_cli(self, model_name: str):
        """Installation via spacy.cli.download"""
        download(model_name)

    def _install_via_subprocess(self, model_name: str):
        """Installation via subprocess"""
        result: subprocess.CompletedProcess[str] = subprocess.run([
            sys.executable, "-m", "spacy", "download", model_name
        ], capture_output=True, text=True, timeout=300, check=True)

        if result.returncode != 0:
            raise Exception(f"Subprocess finished with code {result.returncode}: {result.stderr}")

    def get_available_files(self) -> List[str]:
        """Getting a list of available files in the storage"""
        files: Set[str] = set()
        for metadata in self.metadata:
            filename: Optional[str] = metadata.get('filename')
            if filename:
                files.add(filename)
        return sorted(list(files))

    def _filter_results_by_files(self, results: List[Dict[str, Any]],
                                 target_files: List[str]) -> List[Dict[str, Any]]:
        """Filtering results by file list"""
        if not target_files:
            return results

        normalized_target_files: List[str] = [Path(f).name for f in target_files]

        filtered_results: List[Dict[str, Any]] = []
        for result in results:
            filename: str = result['metadata'].get('filename', '')
            if filename in normalized_target_files:
                filtered_results.append(result)

        return filtered_results

    async def multilingual_smart_search(self,
                                        query: str,
                                        k: int = config.k,
                                        target_languages: List[str] = None,
                                        target_files: List[str] = None,
                                        semantic_weight: float = config.semantic_weight,
                                        keyword_weight: float = config.keyword_weight,
                                        language_weight: float = config.language_weight,
                                        max_languages: int = 10) -> List[Dict[str, Any]]:
        """Smart Multilingual Search"""

        if target_languages is None:
            available_languages: Dict[str, int] = self.get_available_languages()

            if len(available_languages) > max_languages:
                sorted_languages: List[Tuple[str, int]] = sorted(available_languages.items(),
                                                                 key=lambda x: x[1], reverse=True)
                target_languages: List[str] = [lang[0] for lang in sorted_languages[:max_languages]]
            else:
                target_languages: List[str] = list(available_languages.keys())

        if not target_languages:
            return await self.smart_hybrid_search_with_combinations(
                query, k, target_files=target_files
            )

        multilingual_results: List[Dict[str, Any]] = await self.multilingual_search(
            query, k=k * 3, target_languages=target_languages, target_files=target_files
        )

        hybrid_results: List[Dict[str, Any]] = await self.smart_hybrid_search_with_combinations(
            query, k=k * 3, target_files=target_files
        )

        combined_results: Dict[str, Dict[str, Any]] = {}

        for result in multilingual_results:
            chunk_id = f"{result['metadata'].get('filename', '')}_{result['metadata'].get('chunk_id', '')}"
            combined_results[chunk_id] = {
                'metadata': result['metadata'],
                'multilingual_score': result['similarity'],
                'search_language': result.get('search_language', 'unknown'),
                'search_query': result.get('search_query', query),
                'hybrid_score': 0,
                'final_score': 0
            }

        for result in hybrid_results:
            chunk_id: str = f"{result['metadata'].get('filename', '')}_{result['metadata'].get('chunk_id', '')}"

            if chunk_id in combined_results:
                combined_results[chunk_id]['hybrid_score'] = result['combined_score']
            else:
                combined_results[chunk_id] = {
                    'metadata': result['metadata'],
                    'multilingual_score': 0,
                    'search_language': 'original',
                    'search_query': query,
                    'hybrid_score': result['combined_score'],
                    'final_score': 0
                }

        for result in combined_results.values():
            result['final_score'] = (
                    semantic_weight * result['multilingual_score'] +
                    keyword_weight * result['hybrid_score'] +
                    language_weight * (1.0 if result['search_language'] != 'original' else 0.5)
            )

        final_results: List[Dict[str, Any]] = sorted(combined_results.values(),
                                                     key=lambda x: x['final_score'],
                                                     reverse=True)[:k]

        return final_results

    def get_smart_target_languages(self, max_languages: int = config.max_languages,
                                   min_documents: int = config.min_documents) -> List[str]:
        """Selecting Target Languages for Search"""
        available_languages: Dict[str, int] = self.get_available_languages()

        filtered_languages: Dict[str, int] = {
            lang: count for lang, count in available_languages.items()
            if count >= min_documents
        }

        if not filtered_languages:
            return []

        sorted_languages: List[Tuple[str, int]] = sorted(filtered_languages.items(),
                                                         key=lambda x: x[1], reverse=True)

        result: List[str] = [lang[0] for lang in sorted_languages[:max_languages]]
        return result

    async def multilingual_search(self,
                                  query: str,
                                  k: int = config.k,
                                  target_languages: Optional[List[str]] = None,
                                  target_files: Optional[List[str]] = None,
                                  language_boost: Optional[Dict[str, float]] = None,
                                  auto_detect_languages: bool = True) -> List[Dict[str, Any]]:
        """Multilingual Search with Query Translation and File Filtering"""

        if target_languages is None:
            if auto_detect_languages:
                target_languages = self.get_smart_target_languages()
            else:
                available_languages: Dict[str, int] = self.get_available_languages()
                target_languages = list(available_languages.keys())

        if not target_languages:
            results: List[Dict[str, Any]] = await self.search_async(query, k)
            return self._filter_results_by_files(results, target_files)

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

        if target_files:
            all_results = self._filter_results_by_files(all_results, target_files)

        unique_results: List[Dict[str, Any]] = self._deduplicate_results(all_results)
        sorted_results: List[Dict[str, Any]] = sorted(unique_results, key=lambda x: x['similarity'], reverse=True)

        return sorted_results[:k]

    async def search_async(self, query: str, k: int = config.k, threshold: Optional[float] = None,
                           target_files: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Asynchronous Search with File Filtering"""
        return await self.vector_storage.search_async(query, k, threshold)

    def search_by_keyword_combinations(self, keyword_combinations: Dict[int, List[List[str]]],
                                       target_files: List[str] = None) -> List[Dict[str, Any]]:
        """Search by Keyword Combinations with File Filtering"""
        results: List[Dict[str, Any]] = []

        for i, metadata in enumerate(self.metadata):
            if target_files:
                filename = metadata.get('filename', '')
                normalized_target_files = [Path(f).name for f in target_files]
                if filename not in normalized_target_files:
                    continue

            chunk_text: str = metadata.get('chunk_text', '').lower()

            if not chunk_text:
                continue

            combination_matches: defaultdict[int, List[Dict[str, Any]]] = defaultdict(list)
            max_combo_length: int = 0
            total_score: float = 0

            for combo_length in sorted(keyword_combinations.keys(), reverse=True):
                for combo in keyword_combinations[combo_length]:
                    matches_in_combo: int = 0
                    matched_words: List[str] = []

                    for keyword in combo:
                        if keyword in chunk_text:
                            matches_in_combo += chunk_text.count(keyword)
                            matched_words.append(keyword)

                    if len(matched_words) == len(combo):
                        combination_matches[combo_length].append({
                            'combo': combo,
                            'matches': matches_in_combo,
                            'matched_words': matched_words
                        })
                        max_combo_length: int = max(max_combo_length, combo_length)
                        combo_score: float = matches_in_combo * (combo_length ** config.combo_multiplier)
                        total_score += combo_score

            if combination_matches:
                text_words: List[str] = chunk_text.split()
                tf_score: float = total_score / len(text_words) if text_words else 0
                length_bonus: float = max_combo_length * config.length_bonus_multiplier

                all_matched_words: Set[str] = set()
                for combo_data in combination_matches.values():
                    for match_data in combo_data:
                        all_matched_words.update(match_data['matched_words'])

                coverage_ratio: float = len(all_matched_words) / len(
                    set(sum([combo for combos in keyword_combinations.values() for combo in combos], [])))

                results.append({
                    'metadata': metadata,
                    'combination_matches': dict(combination_matches),
                    'max_combo_length': max_combo_length,
                    'total_score': total_score,
                    'tf_score': tf_score,
                    'length_bonus': length_bonus,
                    'coverage_ratio': coverage_ratio,
                    'unique_matched_words': list(all_matched_words),
                    'index': i,
                    'final_keyword_score': total_score + length_bonus
                })

        results.sort(key=lambda x: (x['max_combo_length'], x['final_keyword_score']), reverse=True)
        return results

    async def smart_hybrid_search_with_combinations(
            self,
            query: str,
            k: int = 5,
            target_files: Optional[List[str]] = None,
            semantic_weight: float = config.semantic_weight,
            keyword_weight: float = config.keyword_weight,
            combination_weight: float = config.combination_weight,
            max_combo_length: int = config.max_combo_length,
    ) -> List[Dict[str, Any]]:
        """Smart Hybrid Search with Combinations and File Filtering"""

        keywords: List[str] = self.extract_keywords(query)
        keyword_combinations: Dict[int, List[List[str]]] = self.generate_keyword_combinations(keywords,
                                                                                              max_combo_length)

        semantic_results: List[Dict[str, Any]] = await self.search_async(query, k=k * config.k_multiplier,
                                                                         target_files=target_files)
        combination_results: List[Dict[str, Any]] = self.search_by_keyword_combinations(keyword_combinations,
                                                                                        target_files)

        combined_results: Dict[str, Dict[str, Any]] = {}

        for i, result in enumerate(semantic_results):
            chunk_id: str = f"{result['metadata'].get('filename', '')}_{result['metadata'].get('chunk_id', i)}"
            combined_results[chunk_id] = {
                'metadata': result['metadata'],
                'semantic_score': 1 / (1 + result['distance']),
                'semantic_rank': i + 1,
                'keyword_score': 0,
                'combination_score': 0,
                'max_combo_length': 0,
                'combination_matches': {},
                'unique_matched_words': [],
                'combined_score': 0
            }

        for i, result in enumerate(combination_results):
            chunk_id: str = f"{result['metadata'].get('filename', '')}_{result['metadata'].get('chunk_id', i)}"

            if chunk_id in combined_results:
                combined_results[chunk_id].update({
                    'keyword_score': result['tf_score'],
                    'combination_score': result['final_keyword_score'],
                    'max_combo_length': result['max_combo_length'],
                    'combination_matches': result['combination_matches'],
                    'unique_matched_words': result['unique_matched_words']
                })
            else:
                combined_results[chunk_id] = {
                    'metadata': result['metadata'],
                    'semantic_score': 0,
                    'semantic_rank': len(semantic_results) + 1,
                    'keyword_score': result['tf_score'],
                    'combination_score': result['final_keyword_score'],
                    'max_combo_length': result['max_combo_length'],
                    'combination_matches': result['combination_matches'],
                    'unique_matched_words': result['unique_matched_words'],
                    'combined_score': 0
                }

        for result in combined_results.values():
            norm_semantic: float = result['semantic_score']
            norm_keyword: float = min(result['keyword_score'] * 100, 1.0)
            norm_combination: float = min(result['combination_score'] * 0.1, 1.0)
            combo_length_bonus: float = result['max_combo_length'] * 0.2

            result['combined_score'] = (
                    semantic_weight * norm_semantic +
                    keyword_weight * norm_keyword +
                    combination_weight * norm_combination +
                    combo_length_bonus
            )

        final_results: List[Dict[str, Any]] = sorted(
            combined_results.values(),
            key=lambda x: (x['max_combo_length'], x['combined_score']),
            reverse=True
        )[:k]

        return final_results

    def extract_keywords(self, text: str) -> List[str]:
        """Keyword Extraction"""
        keywords: List[str] = []

        if self.nlp:
            doc = self.nlp(text)
            for token in doc:
                if token.pos_ in ['PROPN'] or (token.pos_ == 'NOUN' and token.text.isupper()):
                    keywords.append(token.text.lower())
                elif not token.is_stop and not token.is_punct and len(token.text) >= 3:
                    if token.pos_ in ['NOUN', 'ADJ']:
                        keywords.append(token.lemma_.lower())

        tech_patterns: List[str] = [
            r'\b[A-Z]{2,}\b',
            r'\b\w*[A-Z]\w*\b',
            r'\b\w+AI\b',
            r'\b\w+-\w+\b',
        ]

        for pattern in tech_patterns:
            matches: List[str] = re.findall(pattern, text)
            keywords.extend([match.lower() for match in matches])

        original_words: List[str] = re.findall(r'\b\w+\b', text.lower())
        keywords.extend([word for word in original_words if len(word) >= 3])
        return list(set(keywords))

    def generate_keyword_combinations(self, keywords: List[str], max_length: int = config.keyword_max_length) -> Dict[
        int, List[List[str]]]:
        """Generating Keyword Combinations"""
        combinations: defaultdict[int, List[List[str]]] = defaultdict(list)

        for length in range(1, min(len(keywords) + 1, max_length + 1)):
            for combo in itertools.combinations(keywords, length):
                combinations[length].append(list(combo))

        return dict(combinations)
