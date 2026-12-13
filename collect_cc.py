import argparse
import gzip
import hashlib
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import pycld2
import requests
import tldextract
from urllib3.exceptions import HTTPError as StreamError
from warcio.archiveiterator import ArchiveIterator
from warcio.exceptions import ArchiveLoadFailed

BUCKET = "https://data.commoncrawl.org/"
YEARS = {2018: "2018-22", 2019: "2019-26", 2020: "2020-29", 2021: "2021-25",
         2022: "2022-27", 2023: "2023-40", 2024: "2024-26", 2025: "2025-26", 2026: "2026-21"}
PRETRAIN = {2020: "2020-50", 2021: "2021-39"}
COLUMNS = ["id", "text", "year", "lang", "domain", "url", "shard", "warc_date", "weight"]
DOMAIN = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)


def wet_paths(name):
    relative = f"crawl-data/{name}/wet.paths.gz"
    for attempt in range(3):
        for suffix in ("", "?download=1"):
            try:
                reply = requests.get(BUCKET + relative + suffix, timeout=(15, 90))
                reply.raise_for_status()
                return gzip.decompress(reply.content)
            except (requests.RequestException, OSError, EOFError) as error:
                last_error = error
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Не удалось скачать {relative}") from last_error


def language(text):
    try:
        reliable, _, details = pycld2.detect(text[:6000].replace("\x00", " "), bestEffort=True)
    except pycld2.error:
        return "other"
    return details[0][1] if reliable and details[0][1] in {"ru", "en"} else "other"


def digest(value):
    return hashlib.blake2b(value.encode(), digest_size=12).hexdigest()


def sample(path, limit, suffix):
    rng = random.Random(f"42:{path}")
    population = Counter()
    retained = defaultdict(list)
    with requests.get(BUCKET + path + suffix, stream=True, timeout=(15, 120)) as reply:
        reply.raise_for_status()
        for rec in ArchiveIterator(reply.raw):
            if rec.rec_type != "conversion":
                continue
            url = rec.rec_headers.get_header("WARC-Target-URI", "")
            timestamp = rec.rec_headers.get_header("WARC-Date", "")
            try:
                host = urlsplit(url).hostname
            except ValueError:
                continue
            if not host or not timestamp[:4].isdigit():
                continue
            text = rec.content_stream().read(60_000).decode("utf-8", errors="ignore").strip()
            if not text:
                continue
            lang = language(text)
            population[lang] += 1
            j = rng.randrange(population[lang])
            pool = retained[lang]
            if len(pool) == limit and j >= limit:
                continue
            domain = DOMAIN(host).top_domain_under_public_suffix or host
            row = {"id": digest(f"{path}\n{url}\n{timestamp}"), "text": text, "year": int(timestamp[:4]),
                   "lang": lang, "domain": domain, "url": url, "shard": path, "warc_date": timestamp}
            if len(pool) < limit:
                pool.append(row)
            else:
                pool[j] = row
    return pd.DataFrame([{**row, "weight": population[lang] / len(pool)}
                         for lang, pool in retained.items() for row in pool])


def collect(snapshots, shards, per_lang, workers, cache, *, allow_partial=False):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    paths = []
    reserves = {}
    audit = []
    for version in snapshots.values():
        name = f"CC-MAIN-{version}"
        file = cache / f"{name}.txt"
        if not file.exists():
            temp = file.with_suffix(".tmp")
            try:
                temp.write_bytes(wet_paths(name))
            except RuntimeError as error:
                if not allow_partial:
                    raise
                print(error, flush=True)
                audit.append({"snapshot": name, "path": "", "status": "index_unavailable",
                              "error": str(error.__cause__ or error)})
                continue
            temp.replace(file)
        items = sorted(file.read_text(encoding="utf-8").splitlines())
        chosen = random.Random(f"42:{name}").sample(items, min(len(items), shards + 10))
        paths.extend(chosen[:shards])
        reserves[name] = iter(chosen[shards:])

    def get(path):
        dest = cache / f"{digest(path)}_{per_lang}.parquet"
        if dest.exists():
            return pd.read_parquet(dest), "cached", ""
        last_error = ""
        for suffix in ("", "?download=1", ""):
            try:
                rows = sample(path, per_lang, suffix)
                if rows.empty:
                    return None, "empty", ""
                temp = dest.with_suffix(".tmp")
                rows.to_parquet(temp, index=False)
                temp.replace(dest)
                print(f"Готов {path}", flush=True)
                return rows, "downloaded", ""
            except (requests.RequestException, StreamError, ArchiveLoadFailed, EOFError) as error:
                last_error = str(error)
        print(f"Недоступен {path}: {last_error}", flush=True)
        return None, "unavailable", last_error

    frames = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while paths:
            retry = []
            for path, (part, status, error) in zip(paths, pool.map(get, paths)):
                snapshot = path.split("/")[1]
                audit.append({"snapshot": snapshot, "path": path, "status": status, "error": error})
                if part is not None:
                    frames.append(part)
                else:
                    fallback = next(reserves[snapshot], None)
                    if fallback:
                        retry.append(fallback)
            paths = retry
    if not frames and not allow_partial:
        raise RuntimeError("Ни один WET-шард не загружен.")
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    frame = frame.loc[frame.year.isin(snapshots)].drop_duplicates("id")
    return frame, pd.DataFrame(audit, columns=["snapshot", "path", "status", "error"])


def subsample(crawl, limit):
    selected = []
    for _, subgroup in crawl.groupby(["shard", "lang"], sort=False):
        frame = subgroup.sort_values("id").head(limit).copy()
        frame["weight"] *= len(subgroup) / len(frame)
        selected.append(frame)
    return pd.concat(selected, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", action="store_true")
    parser.add_argument("--require-coverage", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--shards", type=int, default=3)
    parser.add_argument("--per-lang", type=int, default=180)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--take-per-lang", type=int)
    parser.add_argument("--cache", default="cache/wet")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    snapshots = PRETRAIN if args.sources else YEARS
    frame, audit = collect(snapshots, args.shards, args.per_lang, args.workers, args.cache,
                           allow_partial=args.allow_partial)
    if args.audit:
        args.audit.parent.mkdir(parents=True, exist_ok=True)
        audit.to_csv(args.audit, index=False)
    if args.require_coverage:
        coverage = frame.groupby(["year", "lang"]).shard.nunique()
        missing = [(year, lang) for year in YEARS for lang in ("en", "ru")
                   if coverage.get((year, lang), 0) < 2]
        if missing:
            raise RuntimeError(f"Меньше двух WET-шардов для срезов {missing}. Кэш успешных скачиваний сохранён.")
    if args.take_per_lang and not frame.empty:
        frame = subsample(frame, args.take_per_lang)
    if args.sources and not frame.empty:
        frame = frame.loc[frame.lang.isin(["ru", "en"]) & frame.text.str.len().between(360, 1400)]
        frame = frame.drop_duplicates("url")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    print(frame.groupby(["year", "lang"]).size().to_string() if len(frame)
          else "Нет доступных WET-текстов. Метрики исследования сохранены отдельно.")
