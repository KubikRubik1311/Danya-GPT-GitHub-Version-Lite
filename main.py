import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from datetime import datetime
import re
from knowledge_loader import load_knowledge, update_knowledge

APP_VERSION = "0.1.0"
MEMORY_FILE = Path(__file__).with_name("personal_memory.txt")


def words(text):
    return set(re.findall(r"[a-zа-яё0-9]+", text.lower()))


class DanyaGPT:
    def __init__(self, root):
        self.root = root
        self.root.title(f"Danya GPT — GitHub Version Lite {APP_VERSION}")
        self.root.geometry("820x620")
        self.root.minsize(620, 460)
        self.knowledge = {}
        self.status = tk.StringVar(value="Загружаю базу знаний…")
        self._build_ui()
        self._load_startup()

    def _build_ui(self):
        self.root.configure(bg="#101522")
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background="#101522")
        style.configure("TLabel", background="#101522", foreground="#eaf0ff")
        style.configure("TButton", padding=7)
        header = ttk.Frame(self.root, padding=(14, 12))
        header.pack(fill="x")
        ttk.Label(header, text="Danya GPT", font=("Segoe UI", 19, "bold")).pack(side="left")
        ttk.Label(header, text="GitHub Version Lite", foreground="#8fb8ff").pack(side="left", padx=12, pady=(7, 0))
        self.chat = tk.Text(self.root, wrap="word", state="disabled", bg="#151f31",
                            fg="#eaf0ff", insertbackground="white", relief="flat",
                            padx=14, pady=14, font=("Segoe UI", 11))
        self.chat.pack(fill="both", expand=True, padx=14, pady=(0, 10))
        self.chat.tag_config("user", foreground="#8fc2ff", spacing1=8, spacing3=4)
        self.chat.tag_config("bot", foreground="#9be5d6", spacing1=8, spacing3=4)
        self.chat.tag_config("body", foreground="#eaf0ff", lmargin1=8, lmargin2=8, spacing3=7)
        bottom = ttk.Frame(self.root, padding=(14, 0, 14, 8))
        bottom.pack(fill="x")
        self.entry = ttk.Entry(bottom, font=("Segoe UI", 11))
        self.entry.pack(side="left", fill="x", expand=True, ipady=7)
        self.entry.bind("<Return>", lambda event: self.send())
        ttk.Button(bottom, text="Отправить", command=self.send).pack(side="left", padx=(8, 0))
        controls = ttk.Frame(self.root, padding=(14, 0, 14, 8))
        controls.pack(fill="x")
        ttk.Button(controls, text="Обновить базу знаний", command=self.refresh).pack(side="left")
        ttk.Button(controls, text="Мои заметки", command=self.show_notes).pack(side="left", padx=8)
        ttk.Label(self.root, textvariable=self.status, foreground="#9aa9c2", padding=(14, 5)).pack(anchor="w")
        self._say("Привет! Я Danya GPT Lite.\nЯ умею искать понятия в общей базе знаний и хранить твои локальные заметки.\nНапиши «помощь», чтобы увидеть команды.", "bot")

    def _append(self, text, tag):
        self.chat.configure(state="normal")
        self.chat.insert("end", ("Ты: " if tag == "user" else "Danya GPT: ") + text + "\n\n", tag)
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def _say(self, text, tag="bot"):
        self._append(text, tag)

    def _load_startup(self):
        try:
            self.knowledge = load_knowledge()
            self.status.set(f"База знаний: {len(self.knowledge)} понятий")
        except Exception as exc:
            self.status.set("Не удалось загрузить базу; попробуй обновить её позже.")
            self._say("Пока не получилось загрузить общую базу знаний. Проверь интернет и нажми «Обновить базу знаний».\nПодробность: " + str(exc), "bot")

    def refresh(self):
        self.status.set("Обновляю базу знаний…")
        self.root.update_idletasks()
        try:
            self.knowledge = update_knowledge()
            self.status.set(f"База обновлена: {len(self.knowledge)} понятий")
            self._say(f"Готово! Сейчас в моей базе {len(self.knowledge)} понятий.", "bot")
        except Exception as exc:
            self.status.set("Ошибка обновления базы знаний")
            self._say("Не получилось обновить базу. Проверь подключение к интернету.\n" + str(exc), "bot")

    def _memory(self):
        if not MEMORY_FILE.exists():
            return []
        return MEMORY_FILE.read_text(encoding="utf-8").splitlines()

    def _save_note(self, note):
        note = note.strip()
        if not note:
            return "Напиши, что именно сохранить."
        with MEMORY_FILE.open("a", encoding="utf-8") as file:
            file.write(f"[{datetime.now():%Y-%m-%d %H:%M}] {note}\n")
        return "Сохранил заметку на этом устройстве."

    def show_notes(self):
        notes = self._memory()
        self._say("\n".join(notes) if notes else "Пока заметок нет.", "bot")

    def answer(self, message):
        text = message.strip()
        low = text.lower()
        if not text:
            return
        if low in {"привет", "здравствуй", "здравствуйте", "хай", "ку"}:
            return "Привет! Что будем искать?"
        if low in {"помощь", "что умеешь", "команды", "help"}:
            return ("Мои команды:\n"
                    "• «что такое фотосинтез?» — поиск понятия в общей базе;\n"
                    "• «запомни: ...» — сохранить личную заметку;\n"
                    "• «мои заметки» — показать сохранённое;\n"
                    "• «обновить базу» — загрузить свежую базу знаний.\n\n"
                    "Я пока ранняя Lite-версия: не умею отвечать на любые вопросы как большая языковая модель.")
        if low.startswith(("запомни:", "сохрани:", "запомни ", "сохрани ")):
            note = re.sub(r"^(запомни|сохрани)[: ]*", "", text, flags=re.I)
            return self._save_note(note)
        if low in {"мои заметки", "что ты запомнил", "покажи заметки"}:
            self.show_notes()
            return None
        if low in {"обновить базу", "обнови базу"}:
            self.refresh()
            return None
        if not self.knowledge:
            return "Моя база знаний пока пустая. Подключись к интернету и нажми «Обновить базу знаний»."
        query = words(text)
        if not query:
            return "Напиши вопрос словами, и я попробую найти ответ."
        best_term, best_score = None, 0
        for term, definition in self.knowledge.items():
            term_words = words(term)
            score = len(query & term_words) * 4
            definition_words = words(definition)
            score += min(3, len(query & definition_words))
            if term.lower() in low:
                score += 5
            if score > best_score:
                best_term, best_score = term, score
        if best_term and best_score >= 4:
            return f"{best_term}\n{self.knowledge[best_term]}"
        return ("Я пока не нашёл подходящее понятие в своей базе. "
                "Попробуй сформулировать вопрос короче или спросить «что такое [термин]». "
                "Мои знания ограничены загруженной базой.")

    def send(self):
        message = self.entry.get().strip()
        if not message:
            return
        self.entry.delete(0, "end")
        self._say(message, "user")
        response = self.answer(message)
        if response:
            self._say(response, "bot")


if __name__ == "__main__":
    window = tk.Tk()
    app = DanyaGPT(window)
    window.mainloop()
