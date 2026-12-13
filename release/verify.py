import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from predict import predict


def check_benchmark(public, weights, encoders, *, size=3000, threads=4):
    df = pd.read_parquet(public, columns=["id", "text"]).head(size - 2)
    extra = pd.DataFrame([{"id": "__bench_empty__", "text": ""},
                          {"id": "__bench_long__", "text": ("Example. Пример. " * 40000)[:650_000]}])
    data = pd.concat([df, extra], ignore_index=True)
    artifact = joblib.load(weights)
    durations = []
    with TemporaryDirectory() as work:
        source = Path(work) / "in.jsonl"
        with source.open("w", encoding="utf-8") as handle:
            for row in data.to_dict("records"):
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        outputs = []
        for i in range(2):
            target = Path(work) / f"pred_{i}.csv"
            start = time.perf_counter()
            count = predict(source, target, weights, encoders, threads=threads)
            durations.append(time.perf_counter() - start)
            assert count == len(data)
            outputs.append(pd.read_csv(target, dtype={"id": str}, keep_default_na=False))
        first, second = outputs
    assert first.id.tolist() == second.id.tolist() == data.id.tolist()
    assert np.isfinite(first.score).all() and np.isfinite(second.score).all()
    assert first.pred.isin([0, 1]).all() and first.pred.equals(second.pred)
    delta = float(np.max(np.abs(first.score - second.score)))
    assert delta <= 1e-3
    return {"n_docs": len(data), "seconds": durations, "max_score_delta": delta,
            "same_pred": True, "within_30_minutes": max(durations) <= 1800,
            "encoders": artifact["encoders"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", default="public.parquet")
    ap.add_argument("--weights", default="weights/detector.joblib")
    ap.add_argument("--encoders", default="weights/encoders")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--size", type=int, default=3000)
    ap.add_argument("--output", default="results/benchmark.json")
    args = ap.parse_args()
    result = check_benchmark(args.public, args.weights, args.encoders, size=args.size, threads=args.threads)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
