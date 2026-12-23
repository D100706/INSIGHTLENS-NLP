"""Offline text classification, extractive summarization and heuristic entity extraction."""
import re
from collections import Counter
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def clean_text(text):
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'<[^>]+>', ' ', text)
    return ' '.join(text.split())


def summarize(text, limit=3):
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', clean_text(text)) if s.strip()]
    if len(sentences) <= limit:
        return ' '.join(sentences)
    tokens = lambda s: [w for w in re.findall(r'[a-z]+', s.lower()) if w not in ENGLISH_STOP_WORDS]
    counts = Counter(tokens(' '.join(sentences)))
    scores = [sum(counts[w] for w in tokens(s)) / max(1, len(tokens(s))) for s in sentences]
    selected = sorted(sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)[:limit])
    return ' '.join(sentences[i] for i in selected)


def entities(text):
    # Lightweight heuristic: capitalized multiword spans, not a trained NER model.
    spans = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b', text)
    return list(dict.fromkeys(spans))


def keywords(text, limit=8):
    words = re.findall(r'\b[a-z]{3,}\b', clean_text(text).lower())
    return Counter(w for w in words if w not in ENGLISH_STOP_WORDS).most_common(limit)
