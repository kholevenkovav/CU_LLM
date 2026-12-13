import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from judge import Judge
from study import actual_embeddings, analyse_slice, feature_tables, fit, scores, threshold
from neural import neural_features


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/pairs.parquet")
    ap.add_argument("--public", default="data/public.parquet")
    ap.add_argument("--extra", nargs="+", required=True)
    ap.add_argument("--pair-judge", default="results/judge_pairs.csv")
    ap.add_argument("--pairs-embeddings", default="cache/embeddings/pairs.npz")
    ap.add_argument("--encoders", default="cache/encoders")
    ap.add_argument("--judge-dir", default="cache/flan")
    ap.add_argument("--output", default="results/study/extra_domains.csv")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    pairs = pd.read_parquet(args.pairs)
    public = pd.read_parquet(args.public, columns=["text"])
    data = pd.concat([pd.read_parquet(f) for f in args.extra], ignore_index=True)
    normalized = lambda t: " ".join(t.casefold().split())
    blocked = {normalized(t) for t in pd.concat([pairs.text, public.text])}
    data["clean"] = data.text.map(normalized)
    data = data.loc[~data.clean.isin(blocked)].drop_duplicates("clean").reset_index(drop=True)
    y = pairs.label.to_numpy()
    train, val = [np.flatnonzero(pairs.split.eq(name)) for name in ("train", "val")]
    old = feature_tables(pairs.text.tolist())
    old["embedding"] = actual_embeddings(pairs, args.pairs_embeddings, args.encoders, args.threads)
    old["judge"] = pairs.id.map(pd.read_csv(args.pair_judge, dtype={"id": str}).set_index("id").score).to_numpy()
    new = feature_tables(data.text.tolist())
    new["embedding"] = neural_features(data.text.tolist(), args.encoders, "e5", args.threads)
    new["judge"] = Judge(args.judge_dir, args.threads).score(data.text.tolist())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=args.threads):
        model = fit(train, old, y)
        cuts = {name: threshold(y[val], value) for name, value in scores(model, old, val).items()}
        rows = []
        for domain, part in data.groupby("domain_type"):
            rows += analyse_slice(part, scores(model, new, part.index.to_numpy()), cuts, "ood_" + domain)
        pd.DataFrame(rows).to_csv(output, index=False)
