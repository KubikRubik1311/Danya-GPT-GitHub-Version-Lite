import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from pathlib import Path
from datetime import datetime
from urllib.parse import quote_plus
import re
import webbrowser
import threading
import time
import sys
import shutil
import subprocess
import importlib.util
import urllib.request
import csv
import json
import zipfile
import xml.etree.ElementTree as ET
from knowledge_loader import load_knowledge, update_knowledge
from brain import find_best_concept

APP_VERSION = "0.6.0"
MEMORY_FILE = Path(__file__).with_name("personal_memory.txt")
SCHOOL_MODULE_URL = "https://raw.githubusercontent.com/KubikRubik1311/Danya-GPT-GitHub-Version-Lite/main/school_mode.py"
SCHOOL_MODULE_DIR = Path.home() / ".danya_gpt_lite" / "temporary_modules"
SCHOOL_MODULE_FILE = SCHOOL_MODULE_DIR / "school_mode.py"


def words(text):
    return set(re.findall(r"[a-zа-яё0-9]+", text.lower()))


class SchoolTaskDetector:
    """Tiny built-in detector; the optional tutor module is imported only after consent."""
    @staticmethod
    def looks_like_school_task(message):
        text = message.lower().replace("ё", "е")
        math_signal = bool(re.search(r"\d\s*[+*/=xх-]\s*\d|\b(реши|вычисли|найди значение|уравнение|дроб|процент|задач)", text))
        school_words = ("объясни", "домашн", "упражнен", "номер ", "параграф", "правило", "формул", "задач", "пример")
        subject_words = ("математ", "алгебр", "геометр", "истори", "русск", "физик", "хими", "биолог", "географ", "английск")
        return math_signal or (any(w in text for w in school_words) and any(w in text for w in subject_words))


class DanyaGPT:
    def __init__(self, root):
        self.root = root
        self.root.title(f"Danya GPT — GitHub Version Lite {APP_VERSION}")
        self.root.geometry("820x620")
        self.root.minsize(620, 460)
        self.knowledge = {}
        self.school_tutor = None
        self.school_module = None
        self.school_pending = False
        self.school_pending_task = ""
        self.document_context = ""
        self.last_context = None
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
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
        self.voice_button = ttk.Button(bottom, text="🎙 Голос", command=self.toggle_voice_input)
        self.voice_button.pack(side="left", padx=(8, 0))
        ttk.Button(bottom, text="📎 Файл", command=self.attach_file).pack(side="left", padx=(8, 0))
        ttk.Button(bottom, text="Отправить", command=self.send).pack(side="left", padx=(8, 0))
        controls = ttk.Frame(self.root, padding=(14, 0, 14, 8))
        controls.pack(fill="x")
        ttk.Button(controls, text="Обновить базу знаний", command=self.refresh).pack(side="left")
        ttk.Button(controls, text="Поиск в интернете", command=self.search_web).pack(side="left", padx=8)
        ttk.Button(controls, text="Мои заметки", command=self.show_notes).pack(side="left")
        self._say("Привет! Я Danya GPT Lite.\nЯ умею искать понятия в общей базе знаний и хранить твои локальные заметки.\nНапиши «помощь», чтобы увидеть команды.", "bot")

    def _append(self, text, tag):
        self.chat.configure(state="normal")
        self.chat.insert("end", ("Ты: " if tag == "user" else "Danya GPT: ") + text + "\n\n", tag)
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def _say(self, text, tag="bot"):
        self._append(text, tag)

    def _load_startup(self):
        threading.Thread(target=self._load_knowledge_background, daemon=True).start()
        threading.Thread(target=self._periodic_knowledge_updates, daemon=True).start()

    def _periodic_knowledge_updates(self):
        """Обновляет общую базу знаний каждый час; личная память остаётся локальной."""
        while True:
            time.sleep(3600)
            try:
                knowledge = update_knowledge()
                self.root.after(0, lambda data=knowledge: self._apply_loaded_knowledge(data))
            except Exception as error:
                print(f"Автообновление общей базы знаний не удалось: {error}")

    def _load_knowledge_background(self):
        try:
            knowledge = load_knowledge()
            self.root.after(0, lambda: self._apply_loaded_knowledge(knowledge))
        except Exception:
            self.root.after(0, lambda: self._say(
                "Не удалось получить общую базу знаний. Проверь подключение к интернету и попробуй позже.",
                "bot"
            ))

    def _apply_loaded_knowledge(self, knowledge):
        self.knowledge = knowledge

    def refresh(self):
        threading.Thread(target=self._refresh_knowledge_background, daemon=True).start()

    def _refresh_knowledge_background(self):
        try:
            knowledge = update_knowledge()
            self.root.after(0, lambda: self._apply_loaded_knowledge(knowledge))
        except Exception:
            self.root.after(0, lambda: self._say(
                "Не получилось обновить базу. Проверь подключение к интернету.",
                "bot"
            ))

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

    def attach_file(self):
        path = filedialog.askopenfilename(
            title="Выбери документ",
            filetypes=[("Документы", "*.txt *.md *.csv *.json *.docx *.pdf"),
                       ("Все файлы", "*.*")]
        )
        if not path:
            return
        try:
            content = self._read_document(Path(path))
            if not content.strip():
                raise ValueError("В документе не найден текст.")
            self.document_context = content[:100000]
            self._say(f"Документ «{Path(path).name}» загружен. Я буду учитывать его текст в следующих вопросах. Чтобы заменить документ, прикрепи другой файл.", "bot")
        except Exception as error:
            messagebox.showerror("Не удалось прочитать файл", str(error))

    @staticmethod
    def _read_document(path):
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md", ".csv", ".json"}:
            return path.read_text(encoding="utf-8-sig")
        if suffix == ".docx":
            with zipfile.ZipFile(path) as archive:
                root = ET.fromstring(archive.read("word/document.xml"))
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            return "\n".join("".join(node.itertext()) for node in root.findall(".//w:p", ns))
        if suffix == ".pdf":
            # Use an extractor already present on the computer; do not download or install anything.
            errors = []
            try:
                from pypdf import PdfReader
                text = "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
                if text.strip():
                    return text
                errors.append("pypdf: в PDF нет извлекаемого текстового слоя")
            except ImportError:
                pass
            except Exception as error:
                errors.append("pypdf: " + str(error))

            try:
                import fitz
                with fitz.open(str(path)) as document:
                    text = "\n".join(page.get_text("text") for page in document)
                if text.strip():
                    return text
                errors.append("PyMuPDF: в PDF нет извлекаемого текстового слоя")
            except ImportError:
                pass
            except Exception as error:
                errors.append("PyMuPDF: " + str(error))

            try:
                import pdfplumber
                with pdfplumber.open(str(path)) as document:
                    text = "\n".join(page.extract_text() or "" for page in document.pages)
                if text.strip():
                    return text
                errors.append("pdfplumber: в PDF нет извлекаемого текстового слоя")
            except ImportError:
                pass
            except Exception as error:
                errors.append("pdfplumber: " + str(error))

            pdftotext = shutil.which("pdftotext")
            if pdftotext:
                try:
                    result = subprocess.run(
                        [pdftotext, "-layout", str(path), "-"],
                        capture_output=True, text=True, encoding="utf-8",
                        errors="replace", timeout=30, check=True
                    )
                    if result.stdout.strip():
                        return result.stdout
                    errors.append("pdftotext: в PDF не найден текст")
                except Exception as error:
                    errors.append("pdftotext: " + str(error))

            details = ("\n\nПодробности: " + "; ".join(errors)) if errors else ""
            raise ValueError(
                "Не удалось извлечь текст из PDF. Проводник и просмотрщик Windows "
                "могут открывать PDF, но не предоставляют Danya GPT его текст напрямую. "
                "Если на компьютере уже установлен pypdf, PyMuPDF, pdfplumber или "
                "утилита pdftotext, программа попробует использовать их автоматически. "
                "Для сканированного PDF требуется OCR — распознавание текста; "
                "автоматическое OCR пока не подключено."
                + details
            )
        raise ValueError("Поддерживаются TXT, MD, CSV, JSON, DOCX и PDF.")

    def _answer_from_document(self, question):
        paragraphs = [part.strip() for part in re.split(r"\n{1,}|(?<=[.!?])\s+", self.document_context) if len(part.strip()) > 25]
        query_words = words(question) - {"что", "это", "как", "почему", "расскажи", "объясни", "документ", "файл"}
        ranked = sorted(((len(query_words & words(part)), part) for part in paragraphs), reverse=True)
        useful = [part for score, part in ranked[:4] if score > 0]
        if useful:
            return "Вот подходящие фрагменты из прикреплённого документа (это поиск по тексту, а не полноценное понимание документа):\n\n" + "\n\n".join(useful)
        return "Я не нашёл в документе фрагмент, связанный с вопросом. Попробуй указать термин или точнее сформулировать запрос."

    def show_notes(self):
        notes = self._memory()
        self._say("\n".join(notes) if notes else "Пока заметок нет.", "bot")

    def search_web(self, query=None):
        query = (query if query is not None else self.entry.get()).strip()
        if not query:
            self._say("Сначала введи запрос для поиска в интернете.", "bot")
            self.entry.focus_set()
            return
        url = "https://www.google.com/search?q=" + quote_plus(query)
        opened = webbrowser.open_new_tab(url)
        self._say("Открыл результаты поиска в браузере. Я пока не читаю страницы автоматически." if opened else "Не получилось открыть браузер автоматически. Попробуй скопировать запрос: " + query, "bot")

    def _on_close(self):
        # Remove the temporary module even if the app closes before manual deactivation.
        if self.school_module is not None or SCHOOL_MODULE_FILE.exists():
            self._remove_school_module()
        self.root.destroy()

    def toggle_voice_input(self):
        """Open Windows' built-in voice typing; speech is inserted into the focused entry."""
        if sys.platform != "win32":
            messagebox.showinfo(
                "Голосовой ввод",
                "Эта кнопка использует системную диктовку Windows (Win + H). "
                "На этой системе открой встроенную функцию диктовки вручную, "
                "если она поддерживается."
            )
            return
        try:
            self.entry.focus_set()
            self.root.after(150, self._open_windows_dictation)
        except tk.TclError as error:
            messagebox.showwarning("Голосовой ввод", str(error))

    def _open_windows_dictation(self):
        """Send the native Win+H shortcut so Windows types recognized speech into Entry."""
        if not self.root.winfo_exists():
            return
        try:
            import ctypes
            user32 = ctypes.windll.user32
            vk_lwin = 0x5B
            vk_h = 0x48
            key_up = 0x0002
            user32.keybd_event(vk_lwin, 0, 0, 0)
            user32.keybd_event(vk_h, 0, 0, 0)
            user32.keybd_event(vk_h, 0, key_up, 0)
            user32.keybd_event(vk_lwin, 0, key_up, 0)
            self._say(
                "Открыта системная диктовка Windows. Говори — Windows сама вставит "
                "распознанный текст в поле ввода. Запрос не отправляется автоматически.",
                "bot"
            )
        except Exception as error:
            self._say("Не удалось открыть диктовку Windows: " + str(error), "bot")

    def _install_school_module(self):
        """Download the optional tutor only when the user explicitly activates it."""
        SCHOOL_MODULE_DIR.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(
            SCHOOL_MODULE_URL,
            headers={"User-Agent": "Danya-GPT-Lite"}
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            source = response.read().decode("utf-8")
        # Validate before saving so an HTTP error page cannot become a Python module.
        compile(source, str(SCHOOL_MODULE_FILE), "exec")
        temporary_file = SCHOOL_MODULE_FILE.with_suffix(".py.tmp")
        temporary_file.write_text(source, encoding="utf-8")
        temporary_file.replace(SCHOOL_MODULE_FILE)

        spec = importlib.util.spec_from_file_location("_danya_school_mode", SCHOOL_MODULE_FILE)
        if spec is None or spec.loader is None:
            raise ImportError("Не удалось подготовить школьный модуль.")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(spec.name, None)
            self._remove_school_module()
            raise
        return module

    def _remove_school_module(self):
        """Unload the optional module and delete its downloaded source file."""
        self.school_tutor = None
        self.school_module = None
        sys.modules.pop("_danya_school_mode", None)
        try:
            SCHOOL_MODULE_FILE.unlink(missing_ok=True)
            if SCHOOL_MODULE_DIR.exists() and not any(SCHOOL_MODULE_DIR.iterdir()):
                SCHOOL_MODULE_DIR.rmdir()
        except OSError:
            pass

    def _uninstall_school_module(self):
        self._remove_school_module()

    def answer(self, message):
        text = message.strip()
        low = text.lower().replace("ё", "е").strip(" .!?")
        if self.school_pending:
            if low in {"да", "ага", "конечно", "запускай", "включай", "давай"}:
                try:
                    module = self._install_school_module()
                    self.school_module = module
                    self.school_tutor = module.SchoolTutor()
                    self.school_tutor.active = True
                    self.school_pending = False
                    first_step = self.school_tutor.handle(self.school_pending_task)
                    self.school_pending_task = ""
                    return "Школьный модуль скачан и включён. Он работает локально.\n" + (first_step or "Напиши, с чего хочешь начать.")
                except Exception as error:
                    self.school_pending = False
                    self.school_pending_task = ""
                    self._remove_school_module()
                    return "Не удалось скачать или запустить школьный модуль. Проверь интернет и попробуй ещё раз.\n" + str(error)
            if low in {"нет", "не надо", "отмена", "обычный режим"}:
                self.school_pending = False
                self.school_pending_task = ""
                return "Хорошо, продолжаем в обычном режиме."
            return "Установить и запустить школьный модуль? Ответь «да» или «нет»."
        if self.school_tutor is not None:
            school_reply = self.school_tutor.handle(text)
            if not self.school_tutor.active:
                self._uninstall_school_module()
            if school_reply is not None:
                return school_reply
        elif SchoolTaskDetector.looks_like_school_task(text):
            self.school_pending = True
            self.school_pending_task = text
            return "Похоже, это школьное задание. Установить и запустить школьный модуль? Он будет добавлен только после твоего согласия."
        if not text:
            return
        if re.fullmatch(r"(?:а\s*)?(?:подробнее|почему|зачем|как|пример|примеры|понятнее|что это значит|расскажи больше)\??", low):
            if self.last_context:
                term, definition = self.last_context
                return f"Мы говорили о «{term}»: {definition}\n\nУточни, что именно хочешь разобрать подробнее."
            return "Уточни, пожалуйста: к какому вопросу или теме относится это продолжение?"
        if self.document_context and not low.startswith(("запомни:", "сохрани:", "поиск:")):
            if low in {"забудь документ", "закрой документ", "убери файл"}:
                self.document_context = ""
                return "Текст документа удалён из контекста."
            if len(words(text)) > 1 or any(w in low for w in ("документ", "файл", "текст", "найди", "объясни", "выпиши")):
                return self._answer_from_document(text)
        if low in {"привет", "здравствуй", "здравствуйте", "хай", "ку"}:
            return "Привет! Что будем искать?"
        if low in {"помощь", "что умеешь", "команды", "help"}:
            return ("Мои команды:\n"
                    "• «что такое фотосинтез?» — поиск понятия в общей базе;\n"
                    "• «запомни: ...» — сохранить личную заметку;\n"
                    "• «мои заметки» — показать сохранённое;\n"
                    "• «обновить базу» — загрузить свежую базу знаний;\n"
                    "• «поиск: запрос» — открыть поиск в интернете.\n\n"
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
        search_match = re.match(r"^(?:поиск|найди в интернете|ищи в интернете)[: ]+(.+)$", text, re.I)
        if search_match:
            self.search_web(search_match.group(1))
            return None
        if not self.knowledge:
            return "Моя база знаний пока пустая. Подключись к интернету и нажми «Обновить базу знаний»."
        match = find_best_concept(text, self.knowledge)
        if match:
            term, definition, score = match
            self.last_context = (term, definition)
            return f"{term}\n{definition}"
        return (
            "Я пока не нашёл подходящее понятие в своей базе. "
            "Попробуй спросить «что такое [термин]» или использовать более точные слова. "
            "Мои знания ограничены загруженной базой."
        )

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
