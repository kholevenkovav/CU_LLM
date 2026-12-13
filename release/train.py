import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from threadpoolctl import threadpool_limits

from features import style_matrix
from encoders import SOURCES, download_weights, encoder_folder
from model import fit_base, meta_matrix, meta_model, scores_base
from neural import neural_features
from validation import SEED, metrics, split_public, threshold

LOCAL = ["char", "word", "style", "shape"]
CANDIDATES = {
    "local_without_shape": ["char", "word", "style"],
    "local": LOCAL,
    "ru_only": LOCAL + ["ru"],
    "e5_only": LOCAL + ["e5"],
    "xlm_adapted": LOCAL + ["xlm_repr"],
    "xlm_adapted_ru": LOCAL + ["xlm_repr", "ru"],
    "xlm_adapted_raw_ru": LOCAL + ["xlm_repr", "xlm", "ru"],
    "ettin_ru": LOCAL + ["ettin", "ru"],
    "xlm_ru": LOCAL + ["xlm", "ru"],
    "ettin_xlm_ru": LOCAL + ["ettin", "xlm", "ru"],
    "all": LOCAL + ["ettin", "xlm", "ru", "e5", "xlm_repr"],
}
EXTERNAL = ["ettin", "xlm", "ru", "xlm_repr"]


def get_neural(frame, cache, folder, names, threads):
    data = {}
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    for name in names:
        part = frame if name in {"e5", "xlm_repr"} else frame.loc[frame.split.ne("train")]
        ids = part.id.to_numpy(dtype=str)
        fingerprint = hashlib.sha256(pd.util.hash_pandas_object(
            part[["id", "text"]], index=False).to_numpy().tobytes()).hexdigest()
        path = cache / f"{name}.npz"
        values = None
        if path.exists():
            with np.load(path) as old:
                if "fingerprint" in old and old["fingerprint"].item() == fingerprint:
                    values = old["values"]
        if values is None:
            if not (encoder_folder(folder, name) / "model.onnx").exists():
                download_weights(folder, [name])
            values = neural_features(part.text.tolist(), folder, name, threads)
            np.savez_compressed(path, id=ids, values=values, fingerprint=fingerprint)
            print(f"Готово: {name}", flush=True)
        data[name] = np.zeros((len(frame), *values.shape[1:]), dtype=values.dtype)
        data[name][part.index] = values
    return data


def prepare_scores(frame, splits, style, neural):
    train, val, test = splits
    model = fit_base(frame.text.iloc[train].tolist(), frame.label.iloc[train], style[train])
    embeddings = {}
    for key in ("e5", "xlm_repr"):
        if key in neural:
            embedding = LogisticRegression(C=5, max_iter=400, class_weight="balanced", random_state=SEED)
            vectors = neural[key][:, 1:] if key == "xlm_repr" else neural[key]
            embedding.fit(vectors[train], frame.label.iloc[train])
            embeddings[key] = embedding

    def score(indices):
        result = scores_base(model, frame.text.iloc[indices].tolist(), style[indices])
        for name, value in neural.items():
            if name in embeddings:
                vectors = value[indices, 1:] if name == "xlm_repr" else value[indices]
                result[name] = embeddings[name].decision_function(vectors)
            else:
                result[name] = value[indices]
        if "xlm_repr" in neural:
            result["xlm"] = neural["xlm_repr"][indices, 0]
        return result

    return model, embeddings, score(val), score(test)


def fit_meta(frame, style, splits, val_scores, test_scores, candidates):
    _, val, test = splits
    y_val = frame.label.iloc[val].to_numpy()
    y_test = frame.label.iloc[test].to_numpy()
    cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    group = frame.group_id.iloc[val].to_numpy()
    records = []
    fitted = {}
    for name, features in candidates.items():
        X_val = meta_matrix(val_scores, features, style[val])
        model = meta_model()
        oof = cross_val_predict(model, X_val, y_val, groups=group, cv=cv, method="decision_function")
        cut = threshold(y_val, oof)
        diagnostic = metrics(y_val, oof, cut)
        utility = diagnostic["pr_auc"] + .35 * diagnostic["tpr_at_fpr_1pct"] + .15 * diagnostic["f1"]
        records.append({"split": "val_oof", "model": name, "utility": utility, **diagnostic})
        fitted[name] = (model.fit(X_val, y_val), cut, utility)

    best_utility = max(result[2] for result in fitted.values())
    competitive = [key for key, result in fitted.items() if result[2] >= best_utility - .005]
    best = min(competitive, key=lambda key: (sum(name in SOURCES for name in candidates[key]),
                                             -fitted[key][2]))
    predictions = {}
    for name, features in candidates.items():
        model, cut, _ = fitted[name]
        score = model.decision_function(meta_matrix(test_scores, features, style[test]))
        predictions[name] = score
        records.append({"split": "test", "model": name, "utility": np.nan,
                        **metrics(y_test, score, cut)})
    return best, fitted, predictions, records


def masks(frame):
    return [np.flatnonzero(frame.split.to_numpy() == name) for name in ("train", "val", "test")]


def save_predictions(path, ids, y, score, cut):
    pd.DataFrame({"id": ids, "label": y, "score": score, "pred": (score >= cut).astype(int)}).to_csv(
        path, index=False)


def fit_public(frame, style, neural, out, weight_path):
    splits = masks(frame)
    _, val, test = splits
    models, embeddings, val_scores, test_scores = prepare_scores(frame, splits, style, neural)
    candidates = {key: values for key, values in CANDIDATES.items() if set(values) <= val_scores.keys()}
    best, fitted, predictions, report = fit_meta(frame, style, splits, val_scores, test_scores, candidates)
    for name in val_scores:
        cut = threshold(frame.label.iloc[val], val_scores[name])
        report.append({"split": "test_component", "model": name,
                       **metrics(frame.label.iloc[test], test_scores[name], cut)})
    path = Path(weight_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta, cut, _ = fitted[best]
    features = candidates[best]
    encoders = [k for k in features if k in SOURCES]
    if "xlm_repr" in neural and "xlm" in encoders:
        encoders = [k for k in encoders if k != "xlm"]
        if "xlm_repr" not in encoders:
            encoders.append("xlm_repr")
    artifact = {"base": {key: models[key] for key in LOCAL if key in features}, "meta": meta,
                "features": features, "threshold": cut, "encoders": encoders,
                "embeddings": {k: v for k, v in embeddings.items() if k in features}}
    joblib.dump(artifact, path, compress=3)
    y = frame.label.iloc[test]
    save_predictions(out / "test_predictions.csv", frame.id.iloc[test], y, predictions[best], cut)
    rows = pd.DataFrame(report)
    rows.to_csv(out / "comparison.csv", index=False)
    (out / "selection.json").write_text(json.dumps({"selected": best, "encoders": artifact["encoders"],
                                                     "threshold": cut}, indent=2) + "\n")
    print(rows.round(4).to_string(index=False), flush=True)
    print(f"Выбрано по validation: {best}", flush=True)
    return best, features


def fit_logo(frame, style, neural, chosen, features, out):
    positive = frame.label.eq(1).to_numpy()
    train, val, test = masks(frame)
    rows = []
    for generator in sorted(frame.loc[positive, "generator"].unique()):
        withheld = frame.generator.eq(generator).to_numpy()
        if not withheld[test].any():
            continue
        splits = train[~withheld[train]], val[~withheld[val]], test[~positive[test] | withheld[test]]
        _, _, val_scores, test_scores = prepare_scores(frame, splits, style, neural)
        candidates = {"local": LOCAL, chosen: features}
        _, _, _, report = fit_meta(frame, style, splits, val_scores, test_scores, candidates)
        _, calibration, evaluation = splits
        char_cut = threshold(frame.label.iloc[calibration], val_scores["char"])
        report.append({"split": "test", "model": "char",
                       **metrics(frame.label.iloc[evaluation], test_scores["char"], char_cut)})
        rows.extend({"generator": generator, "n_llm": int(withheld[evaluation].sum()), **row}
                    for row in report if row["split"] == "test")
        pd.DataFrame(rows).to_csv(out / "logo.csv", index=False)
        selected = next(row for row in report if row["split"] == "test" and row["model"] == chosen)
        print(generator, {k: round(selected[k], 4) for k in ("pr_auc", "tpr_at_fpr_1pct", "f1")}, flush=True)


def run(args):
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    frame = split_public(pd.read_parquet(args.public).reset_index(drop=True))
    frame[["id", "group_id", "split"]].to_csv(out / "splits.csv", index=False)
    style = style_matrix(frame.text.tolist())
    neural = get_neural(frame, args.cache, args.encoders, args.names, args.threads)
    with threadpool_limits(limits=args.threads):
        chosen, features = fit_public(frame, style, neural, out, args.weights)
        if args.logo:
            selected = set(features)
            if "xlm" in selected and "xlm_repr" in neural:
                selected.add("xlm_repr")
            fit_logo(frame, style, {k: neural[k] for k in selected if k in neural},
                     chosen, features, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", default="public.parquet")
    ap.add_argument("--weights", default="weights/detector.joblib")
    ap.add_argument("--encoders", default="weights/encoders")
    ap.add_argument("--cache", default="results/neural")
    ap.add_argument("--results", default="results")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--names", nargs="*", choices=list(SOURCES), default=EXTERNAL)
    ap.add_argument("--logo", action="store_true")
    run(ap.parse_args())
