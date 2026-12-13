import re
from collections import Counter

import numpy as np

from validation import WORDS, excerpt

MARKERS = {
    "headings": r"(?m)^[ \t]*#{1,6}\s",
    "bullets": r"(?m)^[ \t]*[-*+•]\s",
    "numbered": r"(?m)^[ \t]*\d+[.)]\s",
    "quote": r"(?m)^[ \t]*>",
    "links": r"https?://\S+|www\.\S+|\]\(",
    "files": r"(?i)\.(?:png|jpe?g|gif|webp|pdf|html|php)\b",
    "html": r"</?[a-zA-Z][^>]{0,80}>|&[a-z]{2,9};",
    "dates": r"\b(?:19|20)\d\d\b",
    "emphasis": r"\*\*|__|```",
    "spaced": r" {2,}|\t|\xa0",
    "sentences": r"[.!?。！？]+",
    "first_person": r"(?i)\b(?:i|me|my|we|our|я|мы|мне|мой|наш|нам)\b",
    "second_person": r"(?i)\b(?:you|your|ты|тебе|вы|вам|ваш)\b",
}
MARKERS = {name: re.compile(pattern) for name, pattern in MARKERS.items()}
CYRILLIC = re.compile(r"[А-Яа-яЁё]")
LATIN = re.compile(r"[A-Za-z]")
NAV = re.compile(r"(?i)\b(?:menu|skip|home|comments?|reply|log in|sign\s+up|privacy|"
                 r"contact|subscribe|cookie|главная|комментарии|поиск|войти|регистрация|подписаться)\b")


def distribution(values):
    if not values:
        return [0.] * 5
    return [float(np.mean(values)), float(np.std(values)),
            *np.quantile(values, [.1, .5, .9]).tolist()]


def part_features(text, full_length):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    words = WORDS.findall(text)
    lower = [w.lower() for w in words]
    nt = max(1, len(text))
    nw = max(1, len(words))
    nl = max(1, len(lines))
    counts = Counter(lower)
    char_counts = Counter(c.lower() for c in text if not c.isspace())
    p = np.fromiter(char_counts.values(), dtype=float)
    p /= max(1., p.sum())
    sentences = [len(WORDS.findall(s)) for s in MARKERS["sentences"].split(text) if s.strip()]
    stats = [np.log1p(full_length), len(CYRILLIC.findall(text)) / nt, len(LATIN.findall(text)) / nt,
             sum(c.isdigit() for c in text) / nt, sum(c.isspace() for c in text) / nt,
             sum(c.isupper() for c in text) / nt, len(counts) / nw,
             len(set(lower[:100])) / max(1, min(nw, 100)),
             sum(n == 1 for n in counts.values()) / max(1, len(counts)),
             len(set(s.lower() for s in lines)) / nl,
             len(NAV.findall(text)) / nw, -float(np.dot(p, np.log2(p))),
             sum(len(line) <= 35 for line in lines) / nl,
             sum(s <= 8 for s in sentences) / max(1, len(sentences))]
    stats += distribution([len(w) for w in words])
    stats += distribution([len(line) for line in lines])
    stats += distribution(sentences)
    stats += [len(pattern.findall(text)) / nw for pattern in MARKERS.values()]
    stats += [text.count(mark) / nt for mark in ("\n", ",", ":", ";", "\u2014", "\u2013", "-", '"',
                                                  "«", "”", "/", "|", "@", "©", "$", "…")]
    for n in (2, 3, 4):
        grams = Counter(zip(*(lower[i:] for i in range(n))))
        stats.append(sum(v - 1 for v in grams.values()) / max(1, nw - n + 1))
    return stats


def style_matrix(texts):
    return np.asarray(
        [part_features(excerpt(t, size=2400), len(t)) + part_features(t[:560], len(t))
         for t in texts], dtype=np.float32,
    )


def word_shapes(text):
    sample = excerpt(text)

    def shape(match):
        word = match.group()
        capital = "U" if word.isupper() else "T" if word[0].isupper() else "w"
        return capital + str(min(len(word), 10))

    return WORDS.sub(shape, re.sub(r"\d+", "0", sample))
