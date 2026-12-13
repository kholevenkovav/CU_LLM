import os
import re
from pathlib import Path

import numpy as np

from encoders import Encoder, encoder_folder


MAX_TOKENS = 128
CYR = re.compile(r"[А-Яа-яЁё]")


def view(text):
    text = " ".join(text[:1050].split())
    return text if len(text) <= 525 else text[:405] + " " + text[-120:]


def neural_features(texts, folder, name, threads=4, encoder=None):
    if name in {"ettin", "ru"}:
        russian = [len(CYR.findall(text[:900])) > .20 * max(1, len(text[:900])) for text in texts]
        indices = [i for i, is_ru in enumerate(russian) if is_ru == (name == "ru")]
    else:
        indices = list(range(len(texts)))
    result = np.zeros(len(texts), dtype=np.float32)
    if not indices:
        return result
    model = encoder or Encoder(encoder_folder(folder, name), threads=threads, max_tokens=MAX_TOKENS,
                               embedding=name == "xlm_repr")
    prefix = "passage: " if name == "e5" else ""
    windows = {i: prefix + view(texts[i]) for i in indices}
    ordered = sorted(indices, key=lambda i: len(windows[i]))
    for start in range(0, len(ordered), 32):
        batch = ordered[start:start + 32]
        values = model.encode([windows[j] for j in batch])
        if values.ndim == 2 and result.ndim == 1:
            result = np.zeros((len(texts), values.shape[1]), dtype=np.float32)
        result[batch] = values
    return result


if __name__ == "__main__":
    import argparse
    import time
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--public", default="public.parquet")
    parser.add_argument("--folder", default="weights/encoders")
    parser.add_argument("--cache", default="results/neural")
    parser.add_argument("--splits")
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--names", nargs="+", required=True)
    args = parser.parse_args()
    df = pd.read_parquet(args.public, columns=["id", "text"])
    if args.splits:
        splits = pd.read_csv(args.splits, dtype={"id": str})
        df = df.merge(splits[["id", "split"]], on="id", validate="one_to_one")
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        start = time.perf_counter()
        part = df if name in {"e5", "xlm_repr"} or "split" not in df else df.loc[df.split.ne("train")]
        values = neural_features(part.text.tolist(), args.folder, name, args.threads)
        np.savez_compressed(cache / f"{name}.npz", id=part.id.to_numpy(dtype=str), values=values)
        print(name, values.shape, round(time.perf_counter() - start, 1), flush=True)
