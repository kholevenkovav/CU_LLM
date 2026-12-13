import argparse
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from build_pairs import digest
from judge import Judge
from generate_local import get_answers, prompt
from llm_cpu import GENERATORS
from study import actual_embeddings, feature_tables, fit, scores, threshold
from neural import neural_features

EDIT = "Copyedit this passage. Fix spelling, grammar and punctuation. Preserve the wording and facts. Return the complete edited passage only.\n"


def edits(model, texts):
    encoded = model.tokenizer.encode_batch([EDIT + text for text in texts])
    ids = np.asarray([t.ids for t in encoded], dtype=np.int64)
    mask = np.asarray([t.attention_mask for t in encoded], dtype=np.int64)
    hidden = model.encoder.run(None, {"input_ids": ids, "attention_mask": mask})[0]
    seq = np.zeros((len(texts), 1), dtype=np.int64)
    finished = np.zeros(len(texts), dtype=bool)
    for _ in range(82):
        args = {"input_ids": seq, "encoder_attention_mask": mask, "encoder_hidden_states": hidden}
        logits = model.decoder.run(["logits"], {key: args[key] for key in model.decoder_fields})[0]
        nxt = logits[:, -1].argmax(axis=1)
        nxt[finished] = 0
        seq = np.column_stack((seq, nxt))
        finished |= nxt == 1
        if finished.all():
            break
    return model.tokenizer.decode_batch(seq[:, 1:].tolist(), skip_special_tokens=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/pairs.parquet")
    ap.add_argument("--pairs-judge", default="results/judge_pairs.csv")
    ap.add_argument("--pairs-embeddings", default="cache/embeddings/pairs.npz")
    ap.add_argument("--encoders", default="cache/encoders")
    ap.add_argument("--judge-dir", default="cache/flan")
    ap.add_argument("--output", default="data/human_edits.parquet")
    ap.add_argument("--metrics", default="results/study/human_edits.csv")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--local-qwen", action="store_true")
    ap.add_argument("--edit-cache", default="cache/human_qwen.jsonl")
    args = ap.parse_args()
    pairs = pd.read_parquet(args.pairs)
    candidates = pairs.query("split == 'test' and label == 0 and lang == 'en' and 140 <= length <= 360").sort_values("id").head(12)
    model = Judge(args.judge_dir, args.threads)
    model.tokenizer.enable_truncation(max_length=192)
    if args.local_qwen:
        candidates = pairs.query("split == 'test' and label == 0 and 140 <= length <= 440").sort_values("id")
        candidates = candidates.groupby("lang", group_keys=False).head(4).reset_index(drop=True)
        items = [(row, "edit") for row in candidates.to_dict("records")]
        journal = Path(args.edit_cache)
        journal.parent.mkdir(parents=True, exist_ok=True)
        records = list(get_answers(items, "qwen-small", journal, 125, False))
        rewritten = [value["text"] for _, _, _, value, _ in records]
        edit_model = GENERATORS["qwen-small"][0]
    else:
        rewritten = edits(model, candidates.text.tolist())
        edit_model = "FLAN-T5-small"
    result = []
    for row, edit in zip(candidates.itertuples(), rewritten):
        similarity = SequenceMatcher(None, row.text, edit, autojunk=False).ratio()
        result.append({"id": digest(f"{row.id}:{edit_model}:edit"), "parent_id": row.id, "text": edit,
                       "original_text": row.text, "label": 0, "lang": row.lang, "similarity": similarity,
                       "accepted": 0.65 <= similarity < .995,
                       "source": "LLMTrace", "generator": edit_model,
                       "prompt": prompt({"text": row.text, "lang": row.lang}, "edit")[0] if args.local_qwen else EDIT + row.text})
    data = pd.DataFrame(result)
    data.to_parquet(args.output, index=False)
    subset = data.query("accepted").reset_index(drop=True)
    if subset.empty:
        print("Нет принятых правок по порогу сходства.")
        raise SystemExit(0)

    source = feature_tables(pairs.text.tolist())
    source["embedding"] = actual_embeddings(pairs, args.pairs_embeddings, args.encoders, args.threads)
    source["judge"] = pairs.id.map(pd.read_csv(args.pairs_judge, dtype={"id": str}).set_index("id").score).to_numpy()
    train = np.flatnonzero(pairs.split.eq("train"))
    val = np.flatnonzero(pairs.split.eq("val"))
    parents = pd.Index(pairs.id).get_indexer(subset.parent_id)
    matrix = feature_tables(subset.text.tolist())
    matrix["embedding"] = neural_features(subset.text.tolist(), args.encoders, "e5", args.threads)
    model.tokenizer.enable_truncation(max_length=144)
    matrix["judge"] = model.score(subset.text.tolist())
    with threadpool_limits(limits=args.threads):
        fitted = fit(train, source, pairs.label.to_numpy())
        cuts = {name: threshold(pairs.label.to_numpy()[val], v) for name, v in scores(fitted, source, val).items()}
        before = scores(fitted, source, parents)
        after = scores(fitted, matrix, np.arange(len(subset)))
    rows = []
    for name in after:
        for i, row in enumerate(subset.itertuples()):
            rows.append({"id": row.id, "parent_id": row.parent_id, "method": name,
                         "pred_before": int(before[name][i] >= cuts[name]),
                         "pred_after": int(after[name][i] >= cuts[name]),
                         "score_before": before[name][i], "score_after": after[name][i]})
    out = Path(args.metrics)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Принятых правок: {len(subset)}/{len(data)}")
