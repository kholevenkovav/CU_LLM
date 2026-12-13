import argparse
import re
from pathlib import Path

import pandas as pd

from cc_share import estimate

TOPICS = {
    "technology": r"software|programming|developer|python|javascript|linux|database|android|программирование|сервер|компьютер|разработчик",
    "science": r"science|scientific|experiment|researchers|astronomy|molecule|physics|учёные|научн\w*|эксперимент|физик\w*",
    "health": r"health|hospital|patients?|medical|disease|medicine|doctor|здоровье|пациент\w*|болезн\w*|больниц\w*|врач\w*",
    "education": r"school|students?|university|teacher|education|coursework|школ\w*|студент\w*|университет\w*|образовани\w*",
    "business_finance": r"business|investment|market|banking|revenue|stocks|salary|рынок|банк\w*|инвестици\w*|компани\w*|экономик\w*",
    "law_politics": r"government|election|parliament|senate|legislation|court|voting|правительств\w*|выбор\w*|парламент\w*|закон\w*|судебн\w*",
    "entertainment": r"movies?|music|songs?|band|cinema|video game|actor|фильм\w*|музык\w*|песн\w*|концерт\w*|игр\w*",
    "sports": r"football|soccer|basketball|tournament|championship|athlete|sports|футбол\w*|баскетбол\w*|спорт\w*|чемпионат\w*|команд\w*",
    "travel": r"travel|hotel|airport|tourism|flights?|tourists?|railway|отел\w*|туризм\w*|рейс\w*|аэропорт\w*|путешеств\w*",
    "retail": r"shipping|delivery|shopping|product|catalog|discount|cart|магазин\w*|доставк\w*|товар\w*|оплат\w*|каталог\w*",
    "food_home": r"recipe|cooking|kitchen|ingredients|baking|garden|furniture|рецепт\w*|кухн\w*|ингредиент\w*|садов\w*|мебел\w*",
    "arts_culture": r"museum|heritage|literature|poetry|theatre|painting|exhibition|музей\w*|литератур\w*|культур\w*|театр\w*|выставк\w*",
}
TOPICS = {key: re.compile(r"\b(?:" + value + r")\b", re.I) for key, value in TOPICS.items()}


def label(text):
    counts = {key: len(matcher.findall(text[:6000])) for key, matcher in TOPICS.items()}
    key = max(counts, key=counts.get)
    return key if counts[key] >= 2 else "unclassified"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--crawl", required=True)
    ap.add_argument("--scores", default="results/cc_share.scores.parquet")
    ap.add_argument("--calibration", default="results/release_public_predictions.csv")
    ap.add_argument("--public", default="data/public.parquet")
    ap.add_argument("--splits", default="results/release_splits.csv")
    ap.add_argument("--output", default="results/cc_topics.csv")
    args = ap.parse_args()
    crawl = pd.read_parquet(args.crawl, columns=["id", "text"])
    topics = crawl.assign(topic=crawl.text.map(label)).drop(columns="text")
    scored = pd.read_parquet(args.scores).merge(topics, on="id", validate="one_to_one")
    assert len(scored) == len(topics)
    public = pd.read_parquet(args.public, columns=["id", "label", "lang"])
    splits = pd.read_csv(args.splits, dtype={"id": str, "group_id": str})
    preds = pd.read_csv(args.calibration, dtype={"id": str})
    test = public.merge(splits, on="id", validate="one_to_one").query("split == 'test'")
    test = test.merge(preds, on="id", validate="one_to_one")
    result, diagnostic, _ = estimate(scored.assign(domain=scored.topic), test)
    output = Path(args.output)
    result.to_csv(output, index=False, float_format="%.8f")
    diagnostic.to_csv(output.with_suffix(".diagnostics.csv"), index=False)
    topics.to_parquet(output.with_suffix(".labels.parquet"), index=False)
