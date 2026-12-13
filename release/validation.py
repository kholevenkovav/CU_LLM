import re
import unicodedata
from urllib.parse import urlsplit

import numpy as np
from datasketch import MinHash, MinHashLSH
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
WORDS = re.compile(r"[^\W\d_]+")


def excerpt(text, size=2200):
    if len(text) <= size:
        return text
    if len(text) <= 2 * size:
        middle = len(text) // 2
        return text[:middle] + " " + text[middle:]
    middle = (len(text) - size) // 2
    return " ".join((text[:size], text[middle:middle + size], text[-size:]))


def group_ids(frame):
    parent = list(range(len(frame)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        left, right = sorted((root(i), root(j)))
        parent[right] = left

    seen = {}
    lsh = MinHashLSH(threshold=.82, num_perm=64)
    shingles = {}
    for i, row in enumerate(frame.itertuples(index=False)):
        clean = " ".join(unicodedata.normalize("NFKC", row.text).casefold().split())
        text_key = ("text", clean)
        duplicate = text_key in seen
        keys = [text_key]
        try:
            parts = urlsplit(row.url or "")
            if parts.hostname:
                keys.append(("url", parts.hostname.lower().removeprefix("www.") + parts.path.rstrip("/")))
        except ValueError:
            pass
        for key in keys:
            join(i, seen.setdefault(key, i))
        if duplicate:
            continue
        words = WORDS.findall(excerpt(clean, size=1400))
        grams = set(zip(words, words[1:], words[2:]))
        if len(grams) < 12:
            continue
        signature = MinHash(num_perm=64, seed=SEED)
        signature.update_batch([" ".join(g).encode() for g in sorted(grams)])
        for j in lsh.query(signature):
            if len(grams & shingles[j]) / len(grams | shingles[j]) >= .82:
                join(i, j)
        lsh.insert(i, signature)
        shingles[i] = grams
    return [str(frame.id.iloc[root(i)]) for i in range(len(frame))]


def split_public(frame):
    groups = group_ids(frame)
    split = np.full(len(frame), "train", dtype=object)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    strata = frame.label.astype(str) + "_" + frame.lang
    for name, (_, indices) in zip(["test", "val"], folds.split(frame, strata, groups)):
        split[indices] = name
    return frame.assign(group_id=groups, split=split)


def threshold(y, score):
    p, r, cuts = precision_recall_curve(y, score)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    best = np.flatnonzero(f1[:-1] == f1[:-1].max())[-1]
    return float(cuts[best])


def metrics(y, score, cut):
    fpr, tpr, _ = roc_curve(y, score)
    return {
        "pr_auc": average_precision_score(y, score),
        "tpr_at_fpr_1pct": float(tpr[fpr <= .01].max()),
        "f1": f1_score(y, score >= cut),
    }


