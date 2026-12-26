import unittest
from school_mode import SchoolTutor


class SchoolTutorTests(unittest.TestCase):
    def test_detects_arithmetic(self):
        self.assertTrue(SchoolTutor.looks_like_school_task("Реши 24 + 18"))

    def test_detects_school_subject_question(self):
        self.assertTrue(SchoolTutor.looks_like_school_task("Объясни правило по математике"))

    def test_ignores_unrelated_chat(self):
        self.assertFalse(SchoolTutor.looks_like_school_task("Привет, как дела?"))

    def test_requires_confirmation_and_starts_tutor(self):
        tutor = SchoolTutor()
        self.assertIn("Запустить школьный режим", tutor.handle("Реши 24 + 18"))
        self.assertTrue(tutor.pending)
        self.assertIn("Школьный режим включён", tutor.handle("Да"))
        self.assertTrue(tutor.active)

    def test_decline_returns_to_normal(self):
        tutor = SchoolTutor()
        tutor.handle("Реши 24 + 18")
        self.assertIsNone(tutor.handle("Нет"))
        self.assertFalse(tutor.pending)
        self.assertFalse(tutor.active)

    def test_exit_tutor(self):
        tutor = SchoolTutor()
        tutor.handle("Реши 24 + 18")
        tutor.handle("Да")
        self.assertIn("выключен", tutor.handle("Выключи школьный режим"))


    def test_can_exit_during_arithmetic_step(self):
        tutor = SchoolTutor()
        tutor.active = True
        tutor.handle("Реши 24 + 18")
        reply = tutor.handle("Выключи школьный режим")
        self.assertIn("выключен", reply)
        self.assertFalse(tutor.active)
        self.assertIsNone(tutor.arithmetic)

    def test_guides_addition_without_revealing_result_first(self):
        tutor = SchoolTutor()
        tutor.active = True
        first = tutor.handle("Реши 24 + 18")
        self.assertIn("20 + 10", first)
        self.assertNotIn("42", first)
        second = tutor.handle("30")
        self.assertIn("4 + 8", second)
        third = tutor.handle("12")
        self.assertIn("30 + 12", third)
        final = tutor.handle("42")
        self.assertIn("Ты сам получил 42", final)


if __name__ == "__main__":
    unittest.main()
