import argparse
import json
import random
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from build_pairs import digest
from judge import Judge
from study import actual_embeddings, analyse_slice, feature_tables, fit, scores, threshold
from neural import neural_features

REPO = "https://github.com/CoffeBank/Ru-hard-detection-dataset"
REVISION = "2d6477427de88ec8ad86698917fe16f49a556b81"
FILES = {
    "news": ("original_news.json", "generated_news.json", "paraphrased_news.json"),
    "essay": ("original_essay.json", "generated_essays.json", "paraphrased_essays.json"),
    "scientific_texts": ("orig_scientific.json", "generated_scientific.json", "paraphrased_scientific.json"),
}


def collect(folder, limit, blocked):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    rng = random.Random(42)
    for domain, files in FILES.items():
        tables = []
        for name in files:
            path = folder / name
            if not path.exists():
                url = f"https://raw.githubusercontent.com/CoffeBank/Ru-hard-detection-dataset/{REVISION}/main/{domain}/{name}"
                temp = path.with_suffix(".part")
                urlretrieve(url, temp)
                rows = json.loads(temp.read_bytes())
                temp.replace(path)
            else:
                rows = json.loads(path.read_bytes())
            tables.append({row["id"]: row for row in rows})
        matches = sorted(set.intersection(*(set(tab) for tab in tables)))
        rng.shuffle(matches)
        count = 0
        for key in matches:
            samples = [table[key] for table in tables]
            if samples[1].get("model") != samples[2].get("model"):
                continue
            if any(" ".join(row["text"].casefold().split()) in blocked for row in samples):
                continue
            group = digest(f"ruhard:{domain}:{key}")
            for i, (name, row) in enumerate(zip(("human", "generated", "paraphrased"), samples)):
                records.append({"id": digest(f"{group}:{name}"), "group_id": group, "domain_type": domain,
                                "lang": "ru", "mode": name, "label": int(i > 0),
                                "source": REPO, "generator": row.get("model", "human"), "text": row["text"],
                                "upstream_id": key, "paraphrase_type": row.get("paraphrasing_type")})
            count += 1
            if count == limit:
                break
    return pd.DataFrame(records)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-cache", default="cache/ruhard")
    ap.add_argument("--pairs", default="data/pairs.parquet")
    ap.add_argument("--public", default="data/public.parquet")
    ap.add_argument("--pair-judge", default="results/judge_pairs.csv")
    ap.add_argument("--pairs-embeddings", default="cache/embeddings/pairs.npz")
    ap.add_argument("--encoders", default="cache/encoders")
    ap.add_argument("--judge-dir", default="cache/flan")
    ap.add_argument("--per-domain", type=int, default=45)
    ap.add_argument("--data", default="data/ru_hard_stress.parquet")
    ap.add_argument("--results", default="results/study")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    pairs = pd.read_parquet(args.pairs)
    public = pd.read_parquet(args.public, columns=["text"])
    blocked = {" ".join(t.casefold().split()) for t in pd.concat([pairs.text, public.text])}
    data = collect(args.source_cache, args.per_domain, blocked)
    data.to_parquet(args.data, index=False)
    train = np.flatnonzero(pairs.split.eq("train"))
    val = np.flatnonzero(pairs.split.eq("val"))
    y = pairs.label.to_numpy()
    source = feature_tables(pairs.text.tolist())
    source["embedding"] = actual_embeddings(pairs, args.pairs_embeddings, args.encoders, args.threads)
    source["judge"] = pairs.id.map(pd.read_csv(args.pair_judge, dtype={"id": str}).set_index("id").score).to_numpy()
    target = feature_tables(data.text.tolist())
    target["embedding"] = neural_features(data.text.tolist(), args.encoders, "e5", args.threads)
    target["judge"] = Judge(args.judge_dir, args.threads).score(data.text.tolist())
    results = []
    with threadpool_limits(limits=args.threads):
        model = fit(train, source, y)
        cuts = {name: threshold(y[val], values) for name, values in scores(model, source, val).items()}
        for domain in ("all", *FILES):
            subset = data if domain == "all" else data.loc[data.domain_type.eq(domain)]
            for variant in ("generated", "paraphrased"):
                part = subset.loc[subset["mode"].isin(["human", variant])]
                results += analyse_slice(part, scores(model, target, part.index.to_numpy()),
                                         cuts, f"{domain}_{variant}")
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out / "ru_hard_metrics.csv", index=False)
    print(pd.DataFrame(results).loc[lambda f: f.split.str.startswith("all")].round(4).to_string(index=False))
