import argparse
import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent / "release"))
from encoders import download_weights
from features import part_features
from neural import neural_features
from validation import excerpt, group_ids, threshold


@lru_cache(maxsize=1)
def official_evaluator():
    path = Path(os.environ.get("NLP_EVALUATOR", "evaluate.py")).resolve()
    spec = importlib.util.spec_from_file_location("official_evaluate", path)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    return evaluator


def core(*args):
    return official_evaluator().core(*args)


def prepare(files, public, output):
    frame = pd.concat([pd.read_parquet(file) for file in files], ignore_index=True)
    normalize = lambda t: " ".join(t.casefold().split())
    blocked = set(public.text.map(normalize))
    frame["normalized"] = frame.text.map(normalize)
    frame = frame.loc[~frame.normalized.isin(blocked)].copy()
    frame = frame.loc[frame.groupby("normalized").label.transform("nunique").eq(1)].copy()
    frame = frame.drop_duplicates("normalized").drop(columns="normalized").reset_index(drop=True)
    frame = frame.loc[frame.groupby("group_id").label.transform("nunique").eq(2)].reset_index(drop=True)

    for_dupes = frame.assign(url=frame.url.where(frame.source.ne("LLMTrace"), ""))
    public_dupes = public[["id", "url", "text"]].assign(id=lambda part: "public:" + part.id)
    near = group_ids(pd.concat([public_dupes, for_dupes[["id", "url", "text"]]], ignore_index=True))
    nearby = pd.Series(near[len(public):], index=frame.index)
    blocked_groups = frame.loc[nearby.isin(set(near[:len(public)])), "group_id"]
    frame = frame.loc[~frame.group_id.isin(blocked_groups)].copy()
    nearby = nearby.loc[frame.index]
    parents = {key: key for key in frame.group_id.unique()}
    first = {}

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for old, near in zip(frame.group_id, nearby):
        first.setdefault(near, old)
        x, y = sorted([root(old), root(first[near])])
        parents[y] = x
    frame["group_id"] = [root(key) for key in frame.group_id]
    ood = frame.domain_type.isin({"question", "paper_abstract", "forum", "code", "science"})
    ood_groups = set(frame.loc[ood, "group_id"])
    in_domain = frame.loc[~frame.group_id.isin(ood_groups)]
    strata = in_domain.label.astype(str) + "_" + in_domain.lang
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    frame["split"] = np.where(frame.group_id.isin(ood_groups), "ood", "train")
    for name, (_, indices) in zip(("test", "val"), splitter.split(in_domain, strata, in_domain.group_id)):
        frame.loc[in_domain.index[indices], "split"] = name
    assert frame.groupby("group_id").split.nunique().max() == 1
    frame.to_parquet(output, index=False)
    return frame


def feature_tables(texts):
    samples = [excerpt(t, size=2300) for t in texts]
    style = np.asarray([part_features(sample, len(text)) for sample, text in zip(samples, texts)])
    confounds = np.asarray([[np.log1p(len(t)), len(t.splitlines()), int("# " in t), int("\n- " in t),
                             int("```" in t), f[1], f[2]] for t, f in zip(texts, style)])
    return {"tfidf": samples, "style": style, "confounds": confounds}


def fit(indices, matrix, labels):
    models = {
        "tfidf": make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=55_000,
                                               min_df=2, sublinear_tf=True, dtype=np.float32),
                              LogisticRegression(C=4, max_iter=500, class_weight="balanced", random_state=42)),
        "style": HistGradientBoostingClassifier(max_iter=130, max_leaf_nodes=12,
                                                class_weight="balanced", random_state=42),
        "confounds": HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=8,
                                                    class_weight="balanced", random_state=42),
        "embedding": LogisticRegression(C=5, max_iter=500, class_weight="balanced", random_state=42),
    }
    for key, model in models.items():
        data = matrix[key]
        model.fit([data[i] for i in indices] if isinstance(data, list) else data[indices], labels[indices])
    return models


def scores(models, matrix, indices):
    answer = {}
    for key, model in models.items():
        data = matrix[key]
        answer[key] = model.decision_function([data[i] for i in indices] if isinstance(data, list) else data[indices])
    if "judge" in matrix:
        answer["judge"] = matrix["judge"][indices]
    return answer


def actual_embeddings(frame, cache_path, encoders, threads):
    cache_path = Path(cache_path)
    ids = frame.id.to_numpy(dtype=str)
    if cache_path.exists():
        with np.load(cache_path) as data:
            if np.array_equal(data["id"], ids):
                return data["values"]
    values = neural_features(frame.text.tolist(), encoders, "e5", threads)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, id=ids, values=values)
    return values


def judge_features(frame, path):
    if path is None:
        return None
    cached = pd.read_csv(path, dtype={"id": str}).set_index("id").score
    return cached.reindex(frame.id).to_numpy()


def analyse_slice(frame, vals, thresholds, name):
    rows = []
    for key, score in vals.items():
        valid = np.isfinite(score)
        data = frame.iloc[np.flatnonzero(valid)]
        pred = score[valid] >= thresholds[key]
        if data.label.nunique() != 2:
            if len(data):
                rows.append({"split": name, "method": key, "n": len(data), "n_llm": int(data.label.sum()),
                             "pred_positive": float(pred.mean())})
            continue
        rows.append({"split": name, "method": key, "n": len(data), "n_llm": int(data.label.sum()),
                     **core(data.label.to_numpy(), score[valid], pred.astype(int))})
    return rows


def run(args):
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    public = pd.read_parquet(args.public)
    frame = prepare([args.pairs, *args.additional], public, args.output_pairs) if args.prepare else pd.read_parquet(args.output_pairs)
    if args.prepare:
        frame.assign(markdown=frame.markdown.astype(int)).groupby(["source", "split", "lang", "label"], as_index=False).agg(
            n=("id", "size"), median_length=("length", "median"), markdown_share=("markdown", "mean")
        ).to_csv(out / "corpus_audit.csv", index=False)
        return
    if not (Path(args.encoders) / "e5/model.onnx").exists():
        download_weights(args.encoders, ["e5"])
    matrix = feature_tables(frame.text.tolist())
    matrix["embedding"] = actual_embeddings(frame, args.pairs_embeddings, args.encoders, args.threads)
    pair_judge = judge_features(frame, args.pairs_judge)
    if pair_judge is not None:
        matrix["judge"] = pair_judge
    labels = frame.label.to_numpy()
    train, val, test = [np.flatnonzero(frame.split.eq(name).to_numpy()) for name in ("train", "val", "test")]
    with threadpool_limits(limits=args.threads):
        models = fit(train, matrix, labels)
        val_scores = scores(models, matrix, val)
        cuts = {key: threshold(labels[val][np.isfinite(x)], x[np.isfinite(x)]) for key, x in val_scores.items()}
        rows = []
        if not args.stress_only:
            sets = {
                "pairs_test": test,
                "short_lt_1000": test[frame.length.iloc[test].lt(1000).to_numpy()],
                "llmtrace_test": test[frame.source.iloc[test].eq("LLMTrace").to_numpy()],
                "own_web_test": test[frame.source.iloc[test].eq("Common Crawl WET").to_numpy()],
            }
            for lang in sorted(frame.lang.iloc[test].unique()):
                sets["pairs_test_" + lang] = test[frame.lang.iloc[test].eq(lang).to_numpy()]
            for domain in sorted(frame.loc[frame.split.eq("ood"), "domain_type"].unique()):
                sets["ood_" + domain] = np.flatnonzero((frame.split.eq("ood") & frame.domain_type.eq(domain)).to_numpy())
            for name, indices in sets.items():
                if len(indices):
                    rows += analyse_slice(frame.iloc[indices], scores(models, matrix, indices), cuts, name)
            for generator in sorted(frame.loc[frame.label.eq(1), "generator"].unique()):
                held = frame.generator.eq(generator).to_numpy()
                tr, dv = train[~held[train]], val[~held[val]]
                te = test[(labels[test] == 0) | held[test]]
                if not held[te].any():
                    continue
                fitted = fit(tr, matrix, labels)
                raw = scores(fitted, matrix, dv)
                thresholds = {key: threshold(labels[dv][np.isfinite(x)], x[np.isfinite(x)]) for key, x in raw.items()}
                rows += analyse_slice(frame.iloc[te], scores(fitted, matrix, te), thresholds, "logo_" + generator)

        if args.stress:
            stress = pd.read_parquet(args.stress)
            stress = stress.loc[stress.parent_id.isin(frame.id.iloc[test])].reset_index(drop=True)
            index = pd.Index(frame.id).get_indexer(stress.parent_id)
            extra_matrix = feature_tables(stress.text.tolist())
            extra_matrix["embedding"] = neural_features(stress.text.tolist(), args.encoders, "e5", args.threads)
            stress_judge = judge_features(stress, args.stress_judge)
            if stress_judge is not None:
                extra_matrix["judge"] = stress_judge
            altered_index = np.arange(len(stress))
            before, after = scores(models, matrix, index), scores(models, extra_matrix, altered_index)
            changes = []
            for key, score in after.items():
                transitions = stress[["id", "parent_id", "lang", "mode", "label"]].copy()
                transitions["method"] = key
                transitions["before"] = (before[key] >= cuts[key]).astype(int)
                transitions["after"] = (score >= cuts[key]).astype(int)
                transitions["score_before"] = before[key]
                transitions["score_after"] = score
                changes.append(transitions)
            pd.concat(changes, ignore_index=True).to_csv(out / "stress_transitions.csv", index=False)
            rows += analyse_slice(frame.iloc[index], before, cuts, "stress_original")
            rows += analyse_slice(stress, after, cuts, "stress_changed")
        if args.stress_only:
            pd.DataFrame(rows).to_csv(out / "rewrite_metrics.csv", index=False)
            return
        pd.DataFrame(rows).to_csv(out / "research_metrics.csv", index=False)
        print(pd.DataFrame(rows).query("split == 'pairs_test'").round(4).to_string(index=False), flush=True)

        public_matrix = feature_tables(public.text.tolist())
        public_matrix["embedding"] = actual_embeddings(public, args.public_embeddings, args.encoders, args.threads)
        public_judge = judge_features(public, args.public_judge)
        if public_judge is not None:
            public_matrix["judge"] = public_judge
        result = []
        for key, score in scores(models, public_matrix, np.arange(len(public))).items():
            if not np.isfinite(score).all():
                print(f"{key}: отсутствуют прогнозы на части public", flush=True)
                continue
            pred = pd.DataFrame({"id": public.id, "score": score, "pred": (score >= cuts[key]).astype(int)})
            pred.to_csv(out / f"public_{key}.csv", index=False)
            values = official_evaluator().evaluate(public, pred, n_boot=0)
            result.append({"method": key, **{k: values[k] for k in ("n", "pr_auc", "roc_auc", "f1",
                                                                   "tpr_at_fpr_1pct", "fpr", "tpr")}})
        pd.DataFrame(result).to_csv(out / "public_comparison.csv", index=False)
        print(pd.DataFrame(result).round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", default="data/public.parquet")
    ap.add_argument("--pairs", default="data/llmtrace_pairs.parquet")
    ap.add_argument("--additional", nargs="*", default=[])
    ap.add_argument("--output-pairs", default="data/pairs.parquet")
    ap.add_argument("--results", default="results/study")
    ap.add_argument("--pairs-judge")
    ap.add_argument("--public-judge")
    ap.add_argument("--stress")
    ap.add_argument("--stress-judge")
    ap.add_argument("--stress-only", action="store_true")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--encoders", default="cache/encoders")
    ap.add_argument("--pairs-embeddings", default="cache/embeddings/pairs.npz")
    ap.add_argument("--public-embeddings", default="cache/embeddings/public.npz")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    if args.stress_only and not args.stress:
        ap.error("--stress-only требует --stress")
    run(args)
