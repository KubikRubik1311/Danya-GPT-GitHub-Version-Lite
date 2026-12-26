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

    def test_question_variants_with_same_answer_stay_in_one_split(self):
        paragraphs = [
            "Пользователь: Объясни коротко: Что такое токен?\nDanya GPT: Токен — единица текста.",
            "Пользователь: Расскажи подробнее: Что такое токен?\nDanya GPT: Токен — единица текста.",
            "Пользователь: Что такое эпоха?\nDanya GPT: Эпоха — полный проход по обучающим данным.",
            "Пользователь: Что такое датасет?\nDanya GPT: Датасет — набор данных.",
            "Пользователь: Что такое внимание?\nDanya GPT: Внимание оценивает важность предыдущих токенов.",
            "Пользователь: Что такое функция потерь?\nDanya GPT: Функция потерь измеряет ошибку предсказаний.",
            "Пользователь: Что такое контекст?\nDanya GPT: Контекст — доступная модели последовательность текста.",
            "Пользователь: Что такое обучение?\nDanya GPT: Обучение меняет параметры модели по примерам.",
            "Пользователь: Что такое генерация?\nDanya GPT: Генерация создаёт текст по предыдущему контексту.",
            "Пользователь: Что такое переобучение?\nDanya GPT: Переобучение ухудшает работу на новых данных.",
        ]
        splits = split_paragraphs(paragraphs, validation_ratio=0.2, test_ratio=0.2, seed=3)
        owners = {}
        for split_name, items in splits.items():
            for item in items:
                answer = item.split("Danya GPT:", 1)[1].strip()
                owners.setdefault(answer, set()).add(split_name)
        self.assertTrue(all(len(names) == 1 for names in owners.values()))
        self.assertEqual(sum(map(len, splits.values())), len(paragraphs))

    def test_limits_repeated_answer_variants(self):
        paragraphs = [
            f"Пользователь: Вариант вопроса номер {i}?\nDanya GPT: Один и тот же ответ."
            for i in range(12)
        ] + [
            f"Пользователь: Независимый вопрос номер {i}?\nDanya GPT: Уникальный ответ номер {i}."
            for i in range(12)
        ]
        splits = split_paragraphs(
            paragraphs, validation_ratio=0.2, test_ratio=0.2,
            seed=4, max_variants_per_answer=3
        )
        kept = [item for group in splits.values() for item in group]
        repeated = [item for item in kept if "Один и тот же ответ." in item]
        self.assertEqual(len(repeated), 3)
        self.assertEqual(len(kept), 15)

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


    def test_diverse_corpus_has_103_distinct_answers(self):
        corpus = Path(__file__).resolve().parents[1] / "data" / "diverse_dialogues_103.txt"
        paragraphs, _ = prepare_paragraphs(corpus.read_text(encoding="utf-8"))
        answers = []
        for paragraph in paragraphs:
            match = __import__("re").search(r"(?im)^Danya GPT:\\s*(.+)$", paragraph)
            self.assertIsNotNone(match, f"Нет ответа в примере: {paragraph[:80]}")
            answers.append(match.group(1).strip())
        self.assertEqual(len(paragraphs), 103)
        self.assertEqual(len(set(answers)), 103)


if __name__ == "__main__":
    unittest.main()
