import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from build_pairs import digest
from judge import Judge
from study import analyse_slice, feature_tables, fit, scores, threshold
from neural import neural_features

FORMAT = re.compile(r"https?://\S+|www\.\S+|(?m:^[ \t]*(?:[-*+]\s+|\d+[.)]\s+))|[#`*_>\[\]<>]")


def normalize(text):
    return " ".join(FORMAT.sub(" ", text).split())


def control(frame):
    rows = []
    for _, pair in frame.groupby("pair_id", sort=False):
        if len(pair) != 2 or pair.label.nunique() != 2:
            continue
        texts = [normalize(t) for t in pair.text]
        size = min(map(len, texts))
        if size < 120:
            continue
        for row, text in zip(pair.to_dict("records"), texts):
            rows.append({**row, "parent_id": row["id"], "id": digest(f"{row['id']}:matched"),
                         "text": text[:size], "length": size, "markdown": False})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/pairs.parquet")
    ap.add_argument("--data", default="data/pairs_control.parquet")
    ap.add_argument("--results", default="results/study/matched_control.csv")
    ap.add_argument("--encoders", default="cache/encoders")
    ap.add_argument("--judge-dir", default="cache/flan")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    frame = control(pd.read_parquet(args.pairs))
    frame.to_parquet(args.data, index=False)
    matrix = feature_tables(frame.text.tolist())
    matching = pd.get_dummies(frame[["lang", "domain_type"]], dtype=float)
    matrix["confounds"] = np.column_stack((frame.length, frame.markdown, matching))
    matrix["embedding"] = neural_features(frame.text.tolist(), args.encoders, "e5", args.threads)
    matrix["judge"] = Judge(args.judge_dir, args.threads).score(frame.text.tolist())
    train, val, test = [np.flatnonzero(frame.split.eq(name)) for name in ("train", "val", "test")]
    y = frame.label.to_numpy()
    with threadpool_limits(limits=args.threads):
        model = fit(train, matrix, y)
        cuts = {name: threshold(y[val], x) for name, x in scores(model, matrix, val).items()}
        rows = analyse_slice(frame.iloc[test], scores(model, matrix, test), cuts, "matched_test")
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.results, index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
