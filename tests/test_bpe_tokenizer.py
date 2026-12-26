import unittest

from danya_core import BPETokenizer, ByteTokenizer, tokenizer_from_dict


class BPETokenizerTests(unittest.TestCase):
    def setUp(self):
        self.corpus = (
            "Привет, мир! Это Danya GPT.\n"
            "Русский текст, латиница ABC xyz, числа 12345.\n"
            "Пробелы   и знаки: !?.,;:() — тоже важны.\n"
            "Привет, мир! Это Danya GPT.\n"
        )
        self.tokenizer = BPETokenizer.train(self.corpus, vocab_size=400, min_frequency=2)

    def test_round_trip_mixed_text(self):
        samples = [
            "Привет, мир!",
            "Danya GPT 123",
            "  несколько   пробелов\n",
            "Ёжик, съешь ещё этих мягких булок!",
            "Кириллица + Latin + punctuation: []{}!?—",
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(sample)), sample)

    def test_vocab_size_matches_merges(self):
        self.assertEqual(self.tokenizer.vocab_size, 256 + len(self.tokenizer.merges))

    def test_serialization_round_trip(self):
        restored = tokenizer_from_dict(self.tokenizer.to_dict())
        self.assertEqual(restored.decode(restored.encode(self.corpus)), self.corpus)

    def test_legacy_byte_tokenizer_fallback(self):
        restored = tokenizer_from_dict(None)
        self.assertIsInstance(restored, ByteTokenizer)
        sample = "Старый checkpoint остаётся совместимым."
        self.assertEqual(restored.decode(restored.encode(sample)), sample)


if __name__ == "__main__":
    unittest.main()
