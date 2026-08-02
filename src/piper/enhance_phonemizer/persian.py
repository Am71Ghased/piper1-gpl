"""Lightweight context-aware Persian phonemization.

This module adapts the LCA approach from
MahtaFetrat/Piper-with-LCA-Phonemizer to current OHF Piper. Heavy optional
dependencies and model assets are loaded only when the backend is enabled.
"""

from __future__ import annotations

import logging
import re
import string
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional, Union

from ..phonemize_espeak import ESPEAK_DATA_DIR, EspeakPhonemizer

PERSIAN_SYMBOLS = set(string.punctuation) | {
    "،", "؛", "«", "»", "؟", "ـ", "“", "”", "…", "–", "—"
}
_SENTENCE_PATTERN = re.compile(r"[^.!?؟\n]+[.!?؟\n]*")


def _split_edge_symbols(word: str) -> tuple[str, str, str]:
    """Return punctuation before, within, and after a token."""
    prefix = ""
    suffix = ""
    while word and word[0] in PERSIAN_SYMBOLS:
        prefix += word[0]
        word = word[1:]
    while word and word[-1] in PERSIAN_SYMBOLS:
        suffix = word[-1] + suffix
        word = word[:-1]
    return prefix, word, suffix


def _is_english(word: str) -> bool:
    return bool(word) and all(
        char.isascii() and (char.isalpha() or char == "'") for char in word
    )


class PersianLcaPhonemizer:
    """Ezafe-aware Persian phonemizer with optional contextual homographs."""

    def __init__(
        self,
        model_path: Union[str, Path],
        homograph_data_path: Optional[Union[str, Path]] = None,
        confidence_threshold: float = 0.7,
        use_cuda: bool = False,
        espeak_data_dir: Union[str, Path] = ESPEAK_DATA_DIR,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")

        try:
            import torch
            from optimum.onnxruntime import ORTModelForTokenClassification
            from transformers import AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "Persian LCA dependencies are missing. Install piper-tts[lca]."
            ) from error

        self._torch = torch
        self.confidence_threshold = confidence_threshold
        self.espeak = EspeakPhonemizer(Path(espeak_data_dir))
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        provider = "CUDAExecutionProvider" if use_cuda else "CPUExecutionProvider"
        self.model = ORTModelForTokenClassification.from_pretrained(
            str(model_path), provider=provider
        )
        self.homograph_words: set[str] = set()
        self.homograph_context: dict[str, dict[str, list[str]]] = {}
        if homograph_data_path is not None:
            self._load_homographs(Path(homograph_data_path))

    def _load_homographs(self, path: Path) -> None:
        """Load HomoRich-style parquet data without doing network I/O."""
        try:
            import pandas as pd
        except ImportError as error:
            raise RuntimeError("pandas and pyarrow are required for homograph data") from error

        if not path.is_file():
            raise FileNotFoundError(f"Homograph dataset not found: {path}")

        dataset = pd.read_parquet(path)
        required = ["Grapheme", "Homograph Grapheme", "IPA Homograph Phoneme"]
        missing = set(required).difference(dataset.columns)
        if missing:
            raise ValueError(f"Homograph dataset is missing columns: {sorted(missing)}")

        context: defaultdict[str, defaultdict[str, list[str]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for row in dataset[required].dropna().itertuples(index=False, name=None):
            sentence, grapheme, ipa = (str(value).strip() for value in row)
            if not grapheme or not ipa:
                continue
            tokens = re.findall(r"[\u0600-\u06FF]+", sentence)
            context[grapheme][ipa].extend(token for token in tokens if token != grapheme)

        self.homograph_context = {
            word: dict(pronunciations) for word, pronunciations in context.items()
        }
        self.homograph_words = set(self.homograph_context)

    def _predict_ezafe(self, text: str) -> list[tuple[str, bool, float]]:
        words = text.split()
        if not words:
            return []
        inputs = self.tokenizer(
            words,
            is_split_into_words=True,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        )
        with self._torch.no_grad():
            outputs = self.model(**inputs)
            probabilities = self._torch.nn.functional.softmax(outputs.logits, dim=-1)
            labels = self._torch.argmax(probabilities, dim=-1)

        results: list[tuple[str, bool, float]] = []
        previous_word_id = None
        for token_index, word_id in enumerate(inputs.word_ids()):
            if word_id is None or word_id == previous_word_id or word_id >= len(words):
                continue
            label = int(labels[0][token_index].item())
            confidence = float(probabilities[0][token_index][label].item())
            results.append((words[word_id], bool(label), confidence))
            previous_word_id = word_id
        return results

    def _espeak_word(self, word: str) -> str:
        voice = "en-us" if _is_english(word) else "fa"
        return " ".join(
            "".join(sentence) for sentence in self.espeak.phonemize(voice, word)
        )

    def _homograph_phoneme(
        self, word: str, context_words: Iterable[str]
    ) -> Optional[str]:
        options = self.homograph_context.get(word)
        if not options:
            return None
        context_counts = Counter(context_words)
        best_phoneme: Optional[str] = None
        best_score = -1.0
        for phoneme, examples in options.items():
            example_counts = Counter(examples)
            score = sum(
                count * example_counts[token]
                for token, count in context_counts.items()
            ) / max(1, len(examples))
            if score > best_score:
                best_score = score
                best_phoneme = phoneme
        return best_phoneme

    def _phonemize_sentence(self, text: str) -> list[str]:
        tags = self._predict_ezafe(text)
        clean_words = [_split_edge_symbols(word)[1] for word, _, _ in tags]
        output: list[str] = []
        for index, (word, needs_ezafe, confidence) in enumerate(tags):
            prefix, core, suffix = _split_edge_symbols(word)
            if not core:
                output.append(",")
                continue
            phoneme = self._homograph_phoneme(core, clean_words) or self._espeak_word(core)
            has_next_word = index + 1 < len(tags) and bool(clean_words[index + 1])
            next_is_and = has_next_word and clean_words[index + 1] == "و"
            if (
                needs_ezafe
                and confidence >= self.confidence_threshold
                and has_next_word
                and not next_is_and
            ):
                if phoneme.endswith(("i", "iː")):
                    phoneme += "je"
                elif not phoneme.endswith(("e", "eː")):
                    phoneme += "e"
            if prefix:
                phoneme = "," + phoneme
            if suffix:
                phoneme += ","
            output.extend(unicodedata.normalize("NFC", phoneme))
            output.append(" ")
        if output and output[-1] == " ":
            output.pop()
        return output

    def phonemize(self, text: str) -> list[list[str]]:
        """Convert Persian text to LCA-corrected IPA, grouped by sentence."""
        sentences = [
            match.group(0).strip() for match in _SENTENCE_PATTERN.finditer(text)
        ]
        return [self._phonemize_sentence(sentence) for sentence in sentences if sentence]
