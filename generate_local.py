import argparse
import json
from pathlib import Path

import pandas as pd

from build_pairs import FORM, digest
from collect_cc import language
from llm_cpu import GENERATORS, ChatModel

MODES = ("rewrite", "title", "continue", "summary")
TASKS = {
    "ru": {
        "rewrite": "Перепиши текст, сохранив факты.",
        "title": "Напиши небольшой текст на тему заголовка.",
        "continue": "Дополни начало. Дай только продолжение.",
        "summary": "Кратко перескажи основные факты.",
        "edit": "Слегка отредактируй стиль: переформулируй одну или две фразы, сохрани все факты. Верни весь текст.",
        "paraphrase": "Перефразируй текст, сохранив смысл и факты.",
    },
    "en": {
        "rewrite": "Rewrite the text, preserving the facts.",
        "title": "Write a short text on the title's topic.",
        "continue": "Continue the opening. Return only the continuation.",
        "summary": "Briefly summarize the main facts.",
        "edit": "Make a light copyedit: reword one or two phrases, keeping every fact. Return the full text.",
        "paraphrase": "Paraphrase the whole text, preserving its meaning and facts.",
    },
}


def prompt(row, mode):
    text = row["text"]
    opening = " ".join(text.split()[:18])
    fragment = {"title": text.splitlines()[0][:130], "continue": opening}.get(mode, text[:1700])
    lang = row["lang"]
    template = {"ru": "Ответь по-русски, только текстом без Markdown.",
                "en": "Write in English, with only the text and no Markdown."}[lang]
    if row.get("domain_type") == "code" and mode == "rewrite":
        template += " Keep code samples unchanged."
    return f"{TASKS[lang][mode]} {template}\n<document>\n{fragment}\n</document>", opening


def get_answers(items, key, journal, max_tokens, cached_only):
    cached = {}
    if journal.exists():
        for line in journal.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            cached[row["key"]] = row
        if journal.stat().st_size:
            with journal.open("rb+") as file:
                file.seek(-1, 2)
                if file.read(1) != b"\n":
                    file.write(b"\n")
    model = None
    with journal.open("a", encoding="utf-8") as sink:
        for i, (row, mode) in enumerate(items, 1):
            message, opening = prompt(row, mode)
            cache_key = digest(f"{row['id']}:{key}:{mode}:{max_tokens}:{message}")
            if cache_key not in cached:
                if cached_only:
                    continue
                if model is None:
                    model = ChatModel(GENERATORS[key][0])
                answer = model.generate([message], max_new_tokens=max_tokens)[0].strip()
                text = opening + "\n\n" + answer if mode == "continue" else answer
                cached[cache_key] = {"key": cache_key, "text": text, "answer_length": len(answer),
                                     "revision": model.revision}
                sink.write(json.dumps(cached[cache_key], ensure_ascii=False) + "\n")
                sink.flush()
            if i % 8 == 0:
                print(f"{key}: {i}/{len(items)}", flush=True)
            out = cached[cache_key]
            accepted = (out["answer_length"] >= 32 and 75 <= len(out["text"]) <= 2.5 * len(row["text"])
                        and language(out["text"]) == row["lang"]
                        and " ".join(out["text"].casefold().split()) != " ".join(row["text"].casefold().split()))
            yield row, mode, message, out, accepted


def run(args):
    input_data = pd.read_parquet(args.sources)
    if args.kind == "pairs":
        input_data = input_data.loc[input_data.text.str.len().between(420, 890)].copy()
        input_data = input_data.loc[input_data.text.str.count(r"[.!?]") >= 3]
        input_data = input_data.sort_values("id").drop_duplicates(["lang", "domain"])
        input_data = input_data.groupby("lang", group_keys=False).head(args.per_lang)
        if set(input_data.lang) != {"ru", "en"}:
            raise ValueError("Нужны источники EN и RU.")
    sources = input_data.to_dict("records")
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    records = []
    audit = []
    models = args.models or (list(GENERATORS) if args.kind == "pairs" else ["qwen-base"])
    for key in models:
        j = list(GENERATORS).index(key)
        if args.kind == "stress":
            items = [(row, "edit" if row["label"] == 0 else "paraphrase") for row in sources]
        elif args.kind == "ood":
            items = [(row, "rewrite") for row in sources]
        else:
            items = [(row, MODES[(i + j) % len(MODES)]) for i, row in enumerate(sources)]
        for row, mode, message, out, accepted in get_answers(
                items, key, cache / f"{args.kind}_{key}.jsonl", args.max_tokens, args.cached_only):
            model, family, model_license = GENERATORS[key]
            parent = row["id"]
            group = row.get("group_id", parent)
            pair_id = digest(f"{parent}:{key}:{mode}")
            audit.append({"id": pair_id, "parent_id": parent, "lang": row["lang"], "generator": model,
                          "mode": mode, "accepted": accepted, "revision": out["revision"]})
            if not accepted:
                continue
            shared = {"lang": row["lang"], "group_id": group, "pair_id": pair_id,
                      "domain_type": row.get("domain_type", "web"), "source": row.get("source", "Common Crawl WET"),
                      "url": row.get("url", ""), "license": row.get("license", "Original publisher terms apply")}
            for field in ("author", "year", "shard", "domain"):
                if field in row:
                    shared[field] = row[field]
            if args.kind == "stress":
                records.append({**shared, "id": digest(f"{pair_id}:stress"), "parent_id": parent,
                                "text": out["text"], "label": row["label"], "generator": model,
                                "generator_family": family, "mode": mode, "prompt": message,
                                "revision": out["revision"], "generator_license": model_license})
            else:
                records.append({**shared, "id": digest(f"{pair_id}:human"), "parent_id": parent,
                                "text": row["text"], "label": 0, "generator": "human",
                                "generator_family": "human", "mode": "original"})
                records.append({**shared, "id": digest(f"{pair_id}:ai"), "parent_id": parent,
                                "text": out["text"], "label": 1, "generator": model,
                                "generator_family": family, "mode": mode, "prompt": message,
                                "revision": out["revision"], "generator_license": model_license})
    if not records:
        raise ValueError("Нет принятых генераций.")
    result = pd.DataFrame(records)
    result["length"] = result.text.str.len()
    result["markdown"] = result.text.map(lambda text: bool(FORM.search(text)))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output, index=False)
    pd.DataFrame(audit).to_csv(output.with_suffix(".audit.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--kind", choices=["pairs", "stress", "ood"], default="pairs")
    ap.add_argument("--cache", default="cache/generation")
    ap.add_argument("--per-lang", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=125)
    ap.add_argument("--models", nargs="+", choices=list(GENERATORS))
    ap.add_argument("--cached-only", action="store_true")
    run(ap.parse_args())
