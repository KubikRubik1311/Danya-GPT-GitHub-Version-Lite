import tempfile
import unittest
from pathlib import Path

from prepare_corpus import prepare_paragraphs, read_corpus_files, split_paragraphs


class PrepareCorpusTests(unittest.TestCase):
    def test_normalizes_and_removes_duplicate_paragraphs(self):
        raw = "  Первый   абзац.  \n\nпервый абзац.\n\nВторой абзац длиннее."
        paragraphs, stats = prepare_paragraphs(raw, min_chars=5)
        self.assertEqual(len(paragraphs), 2)
        self.assertEqual(stats["duplicates"], 1)
        self.assertIn("Первый абзац.", paragraphs[0])

    def test_splits_are_deterministic_and_disjoint(self):
        paragraphs = [f"Абзац номер {i} с уникальным содержанием." for i in range(100)]
        first = split_paragraphs(paragraphs, seed=9)
        second = split_paragraphs(paragraphs, seed=9)
        self.assertEqual(first, second)
        sets = [set(first[name]) for name in ("train", "validation", "test")]
        self.assertFalse(sets[0] & sets[1])
        self.assertFalse(sets[0] & sets[2])
        self.assertFalse(sets[1] & sets[2])
        self.assertEqual(sum(map(len, sets)), len(paragraphs))

    def test_reads_and_combines_multiple_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.txt"
            second = Path(directory) / "second.txt"
            first.write_text("Первый исходный абзац.", encoding="utf-8")
            second.write_text("Второй исходный абзац.", encoding="utf-8")
            combined = read_corpus_files([first, second])
            self.assertIn("Первый исходный абзац.", combined)
            self.assertIn("Второй исходный абзац.", combined)

    def test_missing_source_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            read_corpus_files(["missing-corpus-file.txt"])

    def test_rejects_invalid_ratios(self):
        with self.assertRaises(ValueError):
            split_paragraphs(["one", "two"], 0.7, 0.4)


if __name__ == "__main__":
    unittest.main()
