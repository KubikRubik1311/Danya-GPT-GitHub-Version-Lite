"""Convert the shared concept dictionary into supervised Russian dialogue examples."""
import argparse
import re
from pathlib import Path

QUESTION_TEMPLATES = (
    "Что такое {term}?",
    "Объясни понятие «{term}».",
    "Дай определение термину «{term}».",
)


def read_concepts(paths):
    concepts = {}
    for path in sorted(map(Path, paths)):
        if not path.is_file():
            raise FileNotFoundError(f"Файл базы понятий не найден: {path}")
        for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = raw.strip()
            if not line or line.startswith("#") or " - " not in line:
                continue
            term, definition = line.split(" - ", 1)
            term, definition = term.strip(), definition.strip()
            if term and definition:
                key = re.sub(r"\\s+", " ", term).casefold()
                concepts.setdefault(key, (term, definition, str(path), line_number))
    return list(concepts.values())


def build_dialogues(concepts):
    paragraphs = []
    for term, definition, _, _ in concepts:
        for template in QUESTION_TEMPLATES:
            paragraphs.append(
                f"Пользователь: {template.format(term=term)}\\nDanya GPT: {definition}"
            )
    return paragraphs


def main():
    parser = argparse.ArgumentParser(description="Подготовка диалогов из базы понятий Danya GPT")
    parser.add_argument("--input-dir", default="knowledge")
    parser.add_argument("--out", default="data/knowledge_dialogues.txt")
    args = parser.parse_args()
    source = Path(args.input_dir)
    files = sorted(source.glob("concepts_*.txt"))
    if not files:
        parser.error(f"В {source} не найдены файлы concepts_*.txt")
    concepts = read_concepts(files)
    if len(concepts) < 100:
        parser.error(f"Слишком мало понятий: {len(concepts)}")
    paragraphs = build_dialogues(concepts)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\\n\\n".join(paragraphs) + "\\n", encoding="utf-8")
    print(f"Файлов базы: {len(files)}")
    print(f"Уникальных понятий: {len(concepts)}")
    print(f"Диалоговых примеров: {len(paragraphs)}")
    print(f"Результат: {output}")


if __name__ == "__main__":
    main()
