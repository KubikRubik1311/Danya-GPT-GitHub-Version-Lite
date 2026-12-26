import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from datetime import datetime
from urllib.parse import quote_plus
import re
import webbrowser
import threading
import sys
import json
import queue
import zipfile
import hashlib
import shutil
import importlib.util
import urllib.request
from knowledge_loader import load_knowledge, update_knowledge
from brain import find_best_concept

APP_VERSION = "0.6.0"
MEMORY_FILE = Path(__file__).with_name("personal_memory.txt")
SCHOOL_MODULE_URL = "https://raw.githubusercontent.com/KubikRubik1311/Danya-GPT-GitHub-Version-Lite/main/school_mode.py"
SCHOOL_MODULE_DIR = Path.home() / ".danya_gpt_lite" / "temporary_modules"
SCHOOL_MODULE_FILE = SCHOOL_MODULE_DIR / "school_mode.py"
VOICE_MODEL_DIR = Path.home() / ".danya_gpt_lite" / "voice_model" / "vosk-model-small-ru-0.22"
VOICE_MODEL_URL = "https://huggingface.co/rhasspy/vosk-models/resolve/e7ac2109d134b5f2404ba95389b2fb51916d4cab/ru/vosk-model-small-ru-0.22.zip"
VOICE_MODEL_SHA256 = "961d5ff98a17f4aa6de69864d0aa71fa5bac682301d2b5d17a3f24c5c99a46d4"
VOICE_MODEL_ARCHIVE_SIZE = 46_200_000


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
        self.voice_stop_event = threading.Event()
        self.voice_thread = None
        self.voice_queue = queue.Queue()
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
        self.voice_stop_event.set()
        # Remove the temporary module even if the app closes before manual deactivation.
        if self.school_module is not None or SCHOOL_MODULE_FILE.exists():
            self._remove_school_module()
        self.root.destroy()

    def toggle_voice_input(self):
        """Start or stop local Russian speech recognition without network access after setup."""
        if self.voice_thread is not None and self.voice_thread.is_alive():
            self.voice_stop_event.set()
            self.voice_button.configure(text="Остановка…", state="disabled")
            return
        try:
            import sounddevice  # noqa: F401
            import vosk  # noqa: F401
        except ImportError:
            messagebox.showinfo(
                "Голосовой ввод",
                "Для офлайн-распознавания один раз установи компоненты:\\n\\n"
                "python -m pip install vosk sounddevice\\n\\n"
                "Затем нажми «Голос» ещё раз. Русская модель (около 46 МБ) загрузится один раз и дальше будет работать без интернета."
            )
            return
        self.voice_stop_event.clear()
        while not self.voice_queue.empty():
            try:
                self.voice_queue.get_nowait()
            except queue.Empty:
                break
        self.voice_button.configure(text="Загрузка…", state="disabled")
        self.voice_thread = threading.Thread(target=self._voice_listen_worker, daemon=True)
        self.voice_thread.start()

    def _ensure_voice_model(self):
        if VOICE_MODEL_DIR.is_dir() and (VOICE_MODEL_DIR / "conf").is_dir():
            return
        model_parent = VOICE_MODEL_DIR.parent
        model_parent.mkdir(parents=True, exist_ok=True)
        archive_path = model_parent / "vosk-model-small-ru-0.22.zip.part"
        self.root.after(0, lambda: self._say("Первый запуск голосового ввода: загружаю русскую модель (примерно 46 МБ). Это потребуется только один раз.", "bot"))
        digest = hashlib.sha256()
        request = urllib.request.Request(VOICE_MODEL_URL, headers={"User-Agent": "Danya-GPT-Lite"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response, archive_path.open("wb") as target:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != VOICE_MODEL_SHA256:
                raise ValueError("Контрольная сумма голосовой модели не совпала.")
            with zipfile.ZipFile(archive_path) as archive:
                root = model_parent.resolve()
                for member in archive.infolist():
                    destination = (model_parent / member.filename).resolve()
                    if destination != root and root not in destination.parents:
                        raise ValueError("Архив содержит недопустимый путь.")
                archive.extractall(model_parent)
            if not (VOICE_MODEL_DIR / "conf").is_dir():
                raise RuntimeError("В архиве не найдена папка модели.")
        finally:
            archive_path.unlink(missing_ok=True)

    def _voice_listen_worker(self):
        try:
            import sounddevice as sd
            from vosk import Model, KaldiRecognizer
            self._ensure_voice_model()
            if self.voice_stop_event.is_set():
                return
            model = Model(str(VOICE_MODEL_DIR))
            recognizer = KaldiRecognizer(model, 16000)
            self.root.after(0, lambda: self._voice_status("Слушаю… нажми «Остановить», когда закончишь."))
            audio_queue = queue.Queue()

            def audio_callback(indata, frames, time_info, status):
                if status:
                    pass
                audio_queue.put(bytes(indata))

            chunks = []
            with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype="int16", channels=1, callback=audio_callback):
                while not self.voice_stop_event.is_set():
                    try:
                        data = audio_queue.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if recognizer.AcceptWaveform(data):
                        result = json.loads(recognizer.Result())
                        if result.get("text"):
                            chunks.append(result["text"])
                final_result = json.loads(recognizer.FinalResult())
                if final_result.get("text"):
                    chunks.append(final_result["text"])
            transcript = " ".join(chunks).strip()
            self.root.after(0, lambda value=transcript: self._apply_voice_text(value))
        except Exception as error:
            message = str(error)
            self.root.after(0, lambda value=message: self._voice_failed(value))
        finally:
            self.root.after(0, self._voice_reset_button)

    def _voice_status(self, message):
        self.voice_button.configure(text="■ Остановить", state="normal")
        self._say(message, "bot")

    def _apply_voice_text(self, transcript):
        if transcript:
            current = self.entry.get().strip()
            self.entry.delete(0, "end")
            self.entry.insert(0, (current + " " if current else "") + transcript)
            self.entry.focus_set()
            self._say("Распознано: " + transcript, "bot")
        else:
            self._say("Речь не распознана. Попробуй сказать ещё раз.", "bot")

    def _voice_failed(self, error):
        self._say("Не удалось запустить офлайн-голосовой ввод: " + error, "bot")
        messagebox.showwarning(
            "Голосовой ввод",
            "Проверь, подключён ли микрофон и разрешён ли доступ к нему.\\n\\n" + error
        )

    def _voice_reset_button(self):
        self.voice_button.configure(text="🎙 Голос", state="normal")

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
                    return "Школьный модуль скачан и включён. Он работает локально.\\n" + (first_step or "Напиши, с чего хочешь начать.")
                except Exception as error:
                    self.school_pending = False
                    self.school_pending_task = ""
                    self._remove_school_module()
                    return "Не удалось скачать или запустить школьный модуль. Проверь интернет и попробуй ещё раз.\\n" + str(error)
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
