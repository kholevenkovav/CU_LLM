import argparse
import csv
import json
from itertools import islice
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from model import Detector


def predict(source, target, weights, encoders, *, threads=4, batch_size=96):
    if min(threads, batch_size) < 1:
        raise ValueError("Размер батча и число потоков должны быть положительными.")
    weights = Path(weights)
    artifact = joblib.load(weights)
    detector = Detector(artifact, encoders, threads=threads)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    seen = set()
    try:
        with (open(source, encoding="utf-8") as stream, temp.open("w", encoding="utf-8", newline="") as out,
              threadpool_limits(limits=threads)):
            writer = csv.writer(out)
            writer.writerow(["id", "score", "pred"])
            rows = (json.loads(line) for line in stream if line.strip())
            while batch := list(islice(rows, batch_size)):
                ids = [row["id"] for row in batch]
                for key in ids:
                    if not isinstance(key, str) or key in seen:
                        raise ValueError(f"Некорректный или повторный id: {key!r}")
                    seen.add(key)
                scores = detector.scores([row["text"] for row in batch])
                if not np.isfinite(scores).all():
                    raise ValueError("Скор содержит NaN или бесконечность.")
                writer.writerows((key, float(s), int(s >= artifact["threshold"]))
                                 for key, s in zip(ids, scores))
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return len(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--weights", default="weights/detector.joblib")
    parser.add_argument("--encoders", default="weights/encoders")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    print(predict(args.input, args.output, args.weights, args.encoders, threads=args.threads))
