import tempfile
import unittest
from pathlib import Path

from build_knowledge_corpus import build_dialogues, read_concepts


class KnowledgeCorpusTests(unittest.TestCase):
    def test_all_shared_concepts_become_dialogues(self):
        root = Path(__file__).resolve().parents[1]
        files = sorted((root / "knowledge").glob("concepts_*.txt"))
        concepts = read_concepts(files)
        dialogues = build_dialogues(concepts)
        self.assertGreaterEqual(len(concepts), 600)
        self.assertEqual(len(dialogues), len(concepts) * 3)
        self.assertTrue(all("Пользователь:" in item and "Danya GPT:" in item for item in dialogues))
        self.assertIn("Что такое", dialogues[0])


if __name__ == "__main__":
    unittest.main()
