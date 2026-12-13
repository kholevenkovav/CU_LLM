import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd

from features import MARKERS, NAV
from validation import excerpt


def audit(public, predictions, splits, evaluator, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("official_evaluate", evaluator)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scores = pd.read_csv(predictions, dtype={"id": str})
    groups = pd.read_csv(splits, dtype={"id": str, "group_id": str})
    labels = pd.read_parquet(public).merge(groups, on="id", validate="one_to_one")
    test = labels.loc[labels.split.eq("test")].copy()
    if set(scores.id) != set(test.id) or scores.id.duplicated().any():
        raise ValueError("ID предсказаний не совпадают с ID отложенного сплита.")
    report = module.evaluate(test, scores, n_boot=1000, seed=42)
    (out / "official_test.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    errors = test.merge(scores[["id", "score", "pred"]], on="id", validate="one_to_one")
    errors = errors.loc[errors.label.ne(errors.pred)].copy()
    errors["text_excerpt"] = errors.text.str.slice(0, 400)
    samples = errors.text.map(excerpt)
    errors["lists"] = samples.map(lambda text: len(MARKERS["bullets"].findall(text)) +
                                 len(MARKERS["numbered"].findall(text)))
    errors["headings"] = samples.str.count(MARKERS["headings"])
    errors["navigation_words"] = samples.str.count(NAV)
    errors["links"] = samples.str.count(MARKERS["links"])
    columns = ["id", "lang", "generator", "length", "label", "score", "pred",
               "lists", "headings", "navigation_words", "links", "text_excerpt"]
    pd.concat([errors.query("label == 0").nlargest(8, "score"),
               errors.query("label == 1").nsmallest(8, "score")])[columns].to_csv(
                   out / "errors.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", default="public.parquet")
    ap.add_argument("--predictions", default="results/test_predictions.csv")
    ap.add_argument("--splits", default="results/splits.csv")
    ap.add_argument("--evaluator", default="evaluate.py")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    audit(args.public, args.predictions, args.splits, args.evaluator, args.out)
