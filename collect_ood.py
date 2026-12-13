import argparse
import html
import re
from pathlib import Path

import pandas as pd
import requests

from collect_cc import digest, language

CUTOFF = 1609459200


def clean(text):
    text = re.sub(r"<(?:/p|br\s*/?|/pre)>", "\n", text, flags=re.I)
    return html.unescape(re.sub(r"<[^>]+>", "", text)).strip()


def forum():
    url = "https://hn.algolia.com/api/v1/search"
    for page in range(5):
        response = requests.get(url, params={"tags": "comment", "numericFilters": f"created_at_i<{CUTOFF}",
                                             "hitsPerPage": 100, "page": page}, timeout=30)
        response.raise_for_status()
        for item in response.json()["hits"]:
            link = "https://news.ycombinator.com/item?id=" + item["objectID"]
            yield clean(item.get("comment_text") or ""), link, item.get("author", ""), "Hacker News", "Author's terms"


def code():
    url = "https://api.stackexchange.com/2.3/questions"
    for page in range(1, 5):
        response = requests.get(url, params={"site": "stackoverflow", "todate": CUTOFF, "sort": "votes",
                                  "pagesize": 100, "page": page, "filter": "withbody"}, timeout=30)
        response.raise_for_status()
        for item in response.json()["items"]:
            text = item.get("body", "")
            if "<pre><code>" in text:
                yield clean(text), item["link"], item.get("owner", {}).get("display_name", ""), "Stack Overflow", item.get("content_license", "CC BY-SA")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="data/ood_sources.parquet")
    ap.add_argument("--per-domain", type=int, default=5)
    args = ap.parse_args()
    rows = []
    for domain, iterator in (("forum", forum()), ("code", code())):
        count = 0
        for text, url, author, source, license_ in iterator:
            if 280 <= len(text) <= 950 and language(text) == "en":
                rows.append({"id": digest(url), "text": text, "lang": "en", "url": url, "author": author,
                             "source": source, "license": license_, "domain_type": domain})
                count += 1
                if count == args.per_domain:
                    break
    frame = pd.DataFrame(rows).drop_duplicates("id")
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(target, index=False)
    print(frame.groupby("domain_type").size())
