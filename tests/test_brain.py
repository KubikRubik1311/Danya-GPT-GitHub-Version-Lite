import unittest

from brain import find_best_concept, tokenize


class BrainTests(unittest.TestCase):
    def setUp(self):
        self.knowledge = {
            "Фотосинтез": "Процесс образования органических веществ растениями на свету.",
            "Гравитация": "Взаимное притяжение тел.",
            "Клетка": "Основная структурная единица живого организма.",
        }

    def test_removes_question_words(self):
        self.assertEqual(tokenize("Что такое фотосинтез?"), {"фотосинтез"})

    def test_finds_exact_term_in_question(self):
        result = find_best_concept("Что такое фотосинтез?", self.knowledge)
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "Фотосинтез")

    def test_finds_related_word(self):
        result = find_best_concept("Объясни гравитацию", self.knowledge)
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "Гравитация")

    def test_tolerates_a_small_typo(self):
        result = find_best_concept("Что такое фотосинтезз?", self.knowledge)
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "Фотосинтез")

    def test_does_not_match_unrelated_short_words(self):
        self.assertIsNone(find_best_concept("Что такое кот?", self.knowledge))

    def test_unknown_question_returns_none(self):
        self.assertIsNone(find_best_concept("Как приготовить суп?", self.knowledge))

    def test_empty_knowledge_returns_none(self):
        self.assertIsNone(find_best_concept("Что такое фотосинтез?", {}))


if __name__ == "__main__":
    unittest.main()
