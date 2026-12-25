"""Lightweight, explainable concept matching for Danya GPT Lite."""
import re

_STOP_WORDS = {
    "что", "такое", "это", "как", "почему", "зачем", "когда", "где",
    "кто", "чем", "для", "про", "об", "в", "во", "на", "и", "или",
    "а", "но", "мне", "расскажи", "объясни", "пожалуйста", "the", "what",
    "is", "a", "an", "of", "how", "why", "tell", "me", "about",
}
_SUFFIXES = (
    "иями", "ями", "ами", "ого", "ему", "ыми", "ими", "ать", "ять",
    "ение", "ения", "ений", "остью", "ости", "ов", "ев", "ей",
    "ам", "ям", "ах", "ях", "ом", "ем", "ой", "ый", "ий", "ая",
    "яя", "ое", "ее", "ые", "ие", "ую", "юю", "а", "я", "ы", "и",
    "у", "ю", "е", "о",
)


def tokenize(text):
    """Return normalized informative words; deliberately uses no external NLP packages."""
    tokens = re.findall(r"[a-zа-яё0-9]+", str(text).lower())
    result = set()
    for token in tokens:
        if token in _STOP_WORDS or len(token) < 2:
            continue
        for suffix in _SUFFIXES:
            if len(token) - len(suffix) >= 3 and token.endswith(suffix):
                token = token[:-len(suffix)]
                break
        result.add(token)
    return result


def find_best_concept(question, knowledge, min_score=3):
    """Return (term, definition, score), or None when no useful match exists."""
    query = tokenize(question)
    if not query or not knowledge:
        return None

    best = None
    for term, definition in knowledge.items():
        term_text = str(term).strip()
        definition_text = str(definition).strip()
        term_tokens = tokenize(term_text)
        definition_tokens = tokenize(definition_text)
        overlap = query & term_tokens
        context_overlap = query & definition_tokens

        score = len(overlap) * 5 + min(2, len(context_overlap))
        normalized_question = " ".join(re.findall(r"[a-zа-яё0-9]+", question.lower()))
        normalized_term = " ".join(re.findall(r"[a-zа-яё0-9]+", term_text.lower()))
        if normalized_term and normalized_term in normalized_question:
            score += 8
        if overlap and query.issubset(term_tokens | definition_tokens):
            score += 2

        candidate = (term_text, definition_text, score)
        if best is None or candidate[2] > best[2]:
            best = candidate

    if best is None or best[2] < min_score:
        return None
    return best
