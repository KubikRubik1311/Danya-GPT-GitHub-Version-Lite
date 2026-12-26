"""Лёгкий школьный режим: обучает шагами и не требует расширения базы знаний."""
import re


class SchoolTutor:
    YES = {"да", "ага", "конечно", "запускай", "включай", "давай"}
    NO = {"нет", "не надо", "отмена", "обычный режим"}

    def __init__(self):
        self.pending = False
        self.active = False
        self.topic = ""
        self.arithmetic = None

    @staticmethod
    def looks_like_school_task(message):
        text = message.lower().replace("ё", "е")
        math_signal = bool(re.search(r"\d\s*[+*/=xх-]\s*\d|\b(реши|вычисли|найди значение|уравнение|дроб|процент|задач)", text))
        school_words = ("объясни", "домашн", "упражнен", "номер ", "параграф", "правило", "формул", "задач", "пример")
        subject_words = ("математ", "алгебр", "геометр", "истори", "русск", "физик", "хими", "биолог", "географ", "английск")
        return math_signal or (any(w in text for w in school_words) and any(w in text for w in subject_words))

    def handle(self, message):
        text = message.strip()
        low = text.lower().replace("ё", "е").strip(" .!?")
        if self.pending:
            if low in self.YES:
                self.pending = False
                self.active = True
                return ("Школьный режим включён. Я помогу разобраться, а не просто выдам готовое решение. "
                        "Сначала напиши, что ты уже попробовал, или предложи первый шаг.")
            if low in self.NO:
                self.pending = False
                return None
            return "Запустить школьный режим? Ответь «да» или «нет»."
        if self.active:
            if low in {"выключи школьный режим", "выйти из школьного режима", "обычный режим"}:
                self.active = False
                self.arithmetic = None
                return "Школьный режим выключен. Возвращаемся к обычному общению."
            if self.arithmetic:
                state = self.arithmetic
                if low == "подсказка":
                    return state["hint"]
                if not re.fullmatch(r"\d+", low):
                    return "Для этого шага напиши только число. Если затрудняешься, напиши «подсказка»."
                answer = int(low)
                expected = state["expected"]
                if answer != expected:
                    return f"Пока не совпало. Проверь вычисление: {state['hint']} Попробуй ещё раз."
                if state["stage"] == "tens":
                    state["stage"] = "ones"
                    state["expected"] = state["ones"]
                    state["hint"] = f"Теперь сложи единицы: {state['a'] % 10} + {state['b'] % 10}."
                    return f"Верно! Теперь единицы: сколько будет {state['a'] % 10} + {state['b'] % 10}?"
                if state["stage"] == "ones":
                    state["stage"] = "combine"
                    state["expected"] = state["tens"] + state["ones"]
                    state["hint"] = f"Сложи результаты: {state['tens']} + {state['ones']}."
                    return f"Отлично! Осталось объединить части. Сколько будет {state['tens']} + {state['ones']}?"
                self.arithmetic = None
                return f"Правильно! Ты сам получил {expected}. Почему здесь удобно было разделить числа на десятки и единицы?"
            if low in {"не знаю", "не понимаю", "помоги", "подсказка"}:
                return ("Подсказка: сначала выдели, что известно и что нужно найти. "
                        "Какое правило или действие может связать эти данные?")
            if any(w in low for w in ("покажи похожий пример", "аналогичный пример", "пример попроще")):
                return ("Давай на похожем, более простом примере: сначала определим, какое правило здесь применяется. "
                        "Попробуй назвать правило, а я проверю.")
            if any(w in low for w in ("готовый ответ", "реши полностью", "просто ответ")):
                return ("Могу разобрать исходное задание вместе с тобой, но по одному шагу. "
                        "Напиши, какие данные даны и что требуется найти.")
            addition = re.search(r"(\d+)\s*\+\s*(\d+)", text)
            if addition:
                a, b = map(int, addition.groups())
                tens = (a // 10) * 10 + (b // 10) * 10
                ones = (a % 10) + (b % 10)
                self.arithmetic = {"a": a, "b": b, "tens": tens, "ones": ones,
                                   "stage": "tens", "expected": tens,
                                   "hint": f"Сложи десятки отдельно: {a // 10 * 10} + {b // 10 * 10}."}
                return f"Разберём {a} + {b} по частям. Сначала сложи десятки отдельно: сколько будет {a // 10 * 10} + {b // 10 * 10}? Напиши результат."
            return ("Хорошее начало. Объясни, почему ты выбрал именно этот шаг. "
                    "Я проверю рассуждение и дам следующую подсказку, если понадобится.")
        if self.looks_like_school_task(text):
            self.pending = True
            return "Похоже, это школьное задание. Запустить школьный режим? В нём я буду помогать шагами, задавать наводящие вопросы и проверять твоё понимание."
        return None
