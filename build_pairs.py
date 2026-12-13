import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

REPO = "https://huggingface.co/datasets/iitolstykh/LLMTrace_classification"
REVISION = "252e21e3dca713bc82bc3c1ef73bf533d7c9fc7e"
SOURCE = f"{REPO}/resolve/{REVISION}/test.jsonl"
SOURCE_SHA256 = "6d4431a85a70916ba7af5c19f062eed6c277183d7b4bb5c6cea42f520e717f48"
MODELS = {
    "Qwen/Qwen2.5-72B-Instruct": "Qwen",
    "unsloth/Llama-3.3-70B-Instruct": "Llama",
    "CohereForAI/c4ai-command-r-08-2024": "Cohere",
    "databricks/dbrx-instruct": "DBRX",
    "mistralai/Ministral-8B-Instruct-2410": "Mistral",
    "gemini-2.0-flash": "Gemini",
    "gpt-4o": "OpenAI",
}
MODES = {"create", "expand", "delete", "update"}
FORM = re.compile(r"(?m)^[ \t]*(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+)|```|\*\*")
OOD = {"question", "paper_abstract"}


def digest(text):
    return hashlib.blake2b(text.encode(), digest_size=12).hexdigest()


def row_dict(row, *, label, group, pair_id):
    model = row.get("model") if label else "human"
    text = row["text"].strip()
    return {
        "id": digest(f"{pair_id}:{label}"), "text": text, "label": label,
        "generator": model, "generator_family": MODELS[model] if label else "human",
        "lang": "en" if row["lang"] == "eng" else "ru", "mode": row["prompt_type"] if label else "original",
        "prompt": row.get("prompt"), "group_id": group, "pair_id": pair_id,
        "upstream_topic_id": row["topic_id"],
        "domain_type": row["data_type"], "length": len(text), "source": "LLMTrace",
        "url": REPO, "license": "Apache-2.0 dataset; underlying human sources have their own terms",
        "markdown": bool(FORM.search(text)),
    }


def build(source, per_cell):
    human = defaultdict(list)
    candidates = defaultdict(list)
    with open(source, encoding="utf-8") as lines:
        for line in lines:
            item = json.loads(line)
            if (item["lang"] not in {"ru", "eng"} or not 140 <= len(item["text"].strip()) <= 5000
                    or not item.get("topic_id")):
                continue
            key = (item["lang"], item["data_type"], item["topic_id"])
            if item["label"] == "human":
                human[key].append(item)
            elif item.get("model") in MODELS and item.get("prompt_type") in MODES:
                candidates[key].append(item)

    cells = defaultdict(list)
    for key, originals in human.items():
        for item in candidates.get(key, ()):
            text = item["text"].strip()
            matched = []
            for old in originals:
                original = old["text"].strip()
                ratio = len(text) / len(original)
                if .67 <= ratio <= 1.5 and bool(FORM.search(original)) == bool(FORM.search(text)):
                    if " ".join(original.casefold().split()) != " ".join(text.casefold().split()):
                        matched.append((abs(1 - ratio), old))
            if matched:
                closest = min(matched, key=lambda x: x[0])[1]
                cells[(key[0], item["model"], item["prompt_type"])].append((key, closest, item))

    rng = random.Random(42)
    for pool in cells.values():
        rng.shuffle(pool)
    used_groups = set()
    seen_texts = set()
    selected = []
    for cell in sorted(cells, key=lambda key: (len(cells[key]), key)):
        count = 0
        for key, old, item in cells[cell]:
            if key in used_groups:
                continue
            hashes = {digest(" ".join(row["text"].casefold().split())) for row in (old, item)}
            if hashes & seen_texts or len(hashes) != 2:
                continue
            group = digest(":".join(key))
            selected.extend([row_dict(old, label=0, group=group, pair_id=group),
                             row_dict(item, label=1, group=group, pair_id=group)])
            used_groups.add(key)
            seen_texts.update(hashes)
            count += 1
            if count >= per_cell:
                break
    return pd.DataFrame(selected)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", default="data/llmtrace_pairs.parquet")
    ap.add_argument("--per-cell", type=int, default=9)
    args = ap.parse_args()
    pairs = build(args.source, args.per_cell)
    if pairs.empty:
        raise ValueError("Подходящие пары отсутствуют.")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(args.output, index=False)
    print(pairs.query("label == 1").groupby(["lang", "generator_family", "mode"]).size().to_string())
