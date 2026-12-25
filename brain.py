"""Lightweight, explainable concept matching for Danya GPT Lite."""
import re
from difflib import SequenceMatcher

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
    """Return normalized informative words without external NLP packages."""
    tokens = re.findall(r"[a-zа-яё0-9]+", str(text).lower())
    result = set()
    for original in tokens:
        if original in _STOP_WORDS or len(original) < 2:
            continue
        token = original
        for suffix in _SUFFIXES:
            if len(token) - len(suffix) >= 3 and token.endswith(suffix):
                token = token[:-len(suffix)]
                break
        result.add(token)
    return result


def _similar_token_score(query_tokens, term_tokens):
    """Give a small bonus for a likely typo; ignore short words to avoid false matches."""
    best = 0
    for query_word in query_tokens:
        if len(query_word) < 5:
            continue
        for term_word in term_tokens:
            if len(term_word) < 5 or query_word == term_word:
                continue
            ratio = SequenceMatcher(None, query_word, term_word).ratio()
            if ratio >= 0.84:
                best = max(best, round(ratio * 4))
    return best


def find_best_concept(question, knowledge, min_score=3):
    """Return (term, definition, score), or None when no useful match exists."""
    query = tokenize(question)
    if not query or not knowledge:
        return None

    normalized_question = " ".join(
        re.findall(r"[a-zа-яё0-9]+", str(question).lower())
    )
    best = None

    for term, definition in knowledge.items():
        term_text = str(term).strip()
        definition_text = str(definition).strip()
        term_tokens = tokenize(term_text)
        definition_tokens = tokenize(definition_text)

        overlap = query & term_tokens
        context_overlap = query & definition_tokens
        score = len(overlap) * 6
        score += min(2, len(context_overlap))
        score += _similar_token_score(query - term_tokens, term_tokens)

        normalized_term = " ".join(
            re.findall(r"[a-zа-яё0-9]+", term_text.lower())
        )
        if normalized_term and normalized_term in normalized_question:
            score += 10

        if best is None or score > best[2]:
            best = (term_text, definition_text, score)

    if best is None or best[2] < min_score:
        return None
    return best
