"""Tests for dependency-free Persian LCA helpers."""

import unittest

from piper.enhance_phonemizer.persian import (
    PersianLcaPhonemizer,
    _is_english,
    _split_edge_symbols,
)


class PersianLcaHelpersTest(unittest.TestCase):
    def test_split_persian_punctuation(self) -> None:
        self.assertEqual(_split_edge_symbols("«کتاب؟"), ("«", "کتاب", "؟"))


    def test_english_detection(self) -> None:
        self.assertTrue(_is_english("Piper"))
        self.assertFalse(_is_english("پایپر"))


    def test_confidence_range_is_validated_before_optional_imports(self) -> None:
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            PersianLcaPhonemizer("unused", confidence_threshold=1.1)


if __name__ == "__main__":
    unittest.main()
