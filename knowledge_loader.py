"""Download and validate the public Danya-Knowledge text database."""
import json
from pathlib import Path
from urllib.request import Request, urlopen

BASE_URL = "https://raw.githubusercontent.com/KubikRubik1311/Danya-Knowledge/main"
CACHE_DIR = Path(__file__).with_name("knowledge_cache")
MANIFEST_URL = BASE_URL + "/manifest.json"


def _download(url):
    request = Request(url, headers={"User-Agent": "Danya-GPT-Lite/0.1"})
    with urlopen(request, timeout=15) as response:
        return response.read().decode("utf-8")


def _parse_text(content):
    result = {}
    for line_number, raw in enumerate(content.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if " - " not in line:
            continue
        term, definition = line.split(" - ", 1)
        term, definition = term.strip(), definition.strip()
        if term and definition:
            result[term] = definition
    return result


def _load_from_cache():
    concepts = {}
    if not CACHE_DIR.exists():
        return concepts
    for path in sorted(CACHE_DIR.glob("concepts_*.txt")):
        concepts.update(_parse_text(path.read_text(encoding="utf-8")))
    return concepts


def update_knowledge():
    manifest = json.loads(_download(MANIFEST_URL))
    files = manifest.get("files", [])
    if not files:
        raise ValueError("В манифесте не найден список файлов базы знаний.")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    combined = {}
    for item in files:
        relative_path = item.get("path", "")
        if not relative_path.startswith("knowledge/") or ".." in Path(relative_path).parts:
            raise ValueError("Недопустимый путь к файлу базы знаний.")
        content = _download(BASE_URL + "/" + relative_path)
        parsed = _parse_text(content)
        expected = item.get("concepts")
        if expected is not None and len(parsed) != expected:
            raise ValueError(f"Проверка количества понятий не пройдена: {relative_path}")
        (CACHE_DIR / Path(relative_path).name).write_text(content, encoding="utf-8")
        combined.update(parsed)
    if not combined:
        raise ValueError("Загруженная база знаний оказалась пустой.")
    return combined


def load_knowledge():
    try:
        return update_knowledge()
    except Exception:
        cached = _load_from_cache()
        if cached:
            return cached
        raise
