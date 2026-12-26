import unittest

from prepare_corpus import prepare_paragraphs, split_paragraphs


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

    def test_rejects_invalid_ratios(self):
        with self.assertRaises(ValueError):
            split_paragraphs(["one", "two"], 0.7, 0.4)


if __name__ == "__main__":
    unittest.main()
