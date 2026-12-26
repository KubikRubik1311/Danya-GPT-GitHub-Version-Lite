"""Clean, deduplicate and split dialogue groups without variant leakage."""
import argparse
import hashlib
import random
import re
from pathlib import Path


def normalize_paragraph(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def paragraph_key(text):
    return re.sub(r"\s+", " ", text).casefold()


def group_key(paragraph):
    """Keep question rewrites with the same assistant answer in one split."""
    answers = re.findall(r"(?im)^Danya GPT:\s*(.+)$", paragraph)
    if answers:
        return "answer:" + paragraph_key(" ".join(answers))
    return "paragraph:" + paragraph_key(paragraph)


def prepare_paragraphs(raw_text, min_chars=20):
    if min_chars < 1:
        raise ValueError("min_chars должен быть положительным")
    chunks = re.split(r"\n\s*\n+", raw_text)
    unique, seen = [], set()
    duplicates = too_short = 0
    for chunk in chunks:
        paragraph = normalize_paragraph(chunk)
        if len(paragraph) < min_chars:
            too_short += bool(paragraph)
            continue
        key = paragraph_key(paragraph)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        unique.append(paragraph)
    return unique, {"duplicates": duplicates, "too_short": too_short}


def read_corpus_files(paths):
    parts = []
    for item in paths:
        source = Path(item)
        if not source.is_file():
            raise FileNotFoundError(f"Файл не найден: {source}")
        parts.append(source.read_text(encoding="utf-8"))
    return "\n\n".join(parts)


def split_paragraphs(paragraphs, validation_ratio=0.05, test_ratio=0.05, seed=42, max_variants_per_answer=3):
    if validation_ratio < 0 or test_ratio < 0 or validation_ratio + test_ratio >= 1:
        raise ValueError("Доли validation и test должны быть >= 0, а их сумма < 1")
    if max_variants_per_answer < 1:
        raise ValueError("max_variants_per_answer должен быть не меньше 1")
    groups = {}
    for paragraph in paragraphs:
        groups.setdefault(group_key(paragraph), []).append(paragraph)
    original_count = sum(len(items) for items in groups.values())
    for key, items in groups.items():
        groups[key] = items[:max_variants_per_answer]
    limited_count = sum(len(items) for items in groups.values())
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    total = len(keys)
    test_count = int(total * test_ratio)
    val_count = int(total * validation_ratio)
    if test_ratio > 0 and total >= 3:
        test_count = max(1, test_count)
    if validation_ratio > 0 and total - test_count >= 2:
        val_count = max(1, val_count)
    if test_count + val_count >= total and total:
        raise ValueError("Недостаточно независимых групп для трёх наборов")
    train_end = total - test_count - val_count
    validation_end = total - test_count

    def flatten(selected):
        return [paragraph for key in selected for paragraph in groups[key]]

    return {
        "train": flatten(keys[:train_end]),
        "validation": flatten(keys[train_end:validation_end]),
        "test": flatten(keys[validation_end:]),
    }


def write_splits(splits, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, paragraphs in splits.items():
        path = output / f"{name}.txt"
        path.write_text("\n\n".join(paragraphs) + ("\n" if paragraphs else ""), encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description="Подготовка текстового корпуса Danya GPT")
    parser.add_argument("--input", nargs="+", required=True, help="Один или несколько UTF-8 файлов")
    parser.add_argument("--output-dir", default="data/prepared")
    parser.add_argument("--min-chars", type=int, default=20)
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-variants-per-answer", type=int, default=3)
    args = parser.parse_args()
    try:
        raw = read_corpus_files(args.input)
    except (OSError, UnicodeError) as error:
        parser.error(str(error))
    paragraphs, stats = prepare_paragraphs(raw, args.min_chars)
    if len(paragraphs) < 3:
        parser.error("Нужно минимум три уникальных абзаца подходящей длины.")
    try:
        splits = split_paragraphs(paragraphs, args.validation_ratio, args.test_ratio, args.seed, args.max_variants_per_answer)
    except ValueError as error:
        parser.error(str(error))
    output = write_splits(splits, args.output_dir)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(f"Исходных файлов: {len(args.input)}")
    print(f"Общий SHA-256: {digest}")
    print(f"Уникальных абзацев: {len(paragraphs)}")
    print(f"Независимых групп ответов: {len({group_key(p) for p in paragraphs})}")
    print(f"Оставлено примеров после ограничения повторов: {sum(map(len, splits.values()))}; исходно: {len(paragraphs)}")
    print(f"Удалено повторов: {stats['duplicates']}; коротких фрагментов: {stats['too_short']}")
    for name, items in splits.items():
        print(f"{name}: {len(items)} абз., {sum(map(len, items))} символов")
    print(f"Файлы сохранены в: {output.resolve()}")
    print("Проверь лицензии, точность, приватность и смысловые дубликаты перед обучением.")


if __name__ == "__main__":
    main()
