import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "release"))
from predict import predict


def score(frame, weights, encoders, threads):
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "input.jsonl"
        with source.open("w", encoding="utf-8") as handle:
            for row in frame[["id", "text"]].to_dict("records"):
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        target = source.with_suffix(".csv")
        predict(source, target, weights, encoders, threads=threads)
        output = pd.read_csv(target, dtype={"id": str}, keep_default_na=False)
    return frame.merge(output, on="id", validate="one_to_one")


def rates(rows, n_boot, rng):
    blocks = rows.assign(fp=rows.pred * (1 - rows.label), tp=rows.pred * rows.label,
                         neg=1 - rows.label).groupby("group_id")[["fp", "tp", "neg", "label"]].sum().to_numpy()
    cases = len(blocks)
    draws = rng.multinomial(cases, np.full(cases, 1 / cases), size=n_boot) @ blocks
    total = blocks.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return total[0] / total[2], total[1] / total[3], draws[:, 0] / draws[:, 2], draws[:, 1] / draws[:, 3]


def corrected(q, fpr, tpr):
    q, fpr, tpr = np.broadcast_arrays(q, fpr, tpr)
    out = np.divide(q - fpr, tpr - fpr, out=np.full(q.shape, np.nan),
                    where=(tpr - fpr >= .05))
    return np.clip(out, 0, 1)


def estimate(crawl, holdout, n_boot=1200):
    rng = np.random.default_rng(42)
    calibration = {}
    cal_info = []
    for lang in ("all", "en", "ru", "other"):
        rows = holdout if lang == "all" else holdout.loc[holdout.lang.eq(lang)]
        count = rows.label.value_counts()
        pooled = min(count.get(0, 0), count.get(1, 0)) < 20
        calibration[lang] = calibration["all"] if pooled and lang != "all" else rates(rows, n_boot, rng)
        fpr, tpr = calibration[lang][:2]
        cal_info.append({"lang": lang, "calibration": "all" if pooled else lang,
                         "n_language": len(rows), "fpr": fpr, "tpr": tpr})

    top = crawl.groupby("domain").weight.sum().nlargest(15).index.tolist()
    result = []
    diagnostics = []
    crawl = crawl.assign(weighted=crawl.weight * crawl.pred)
    for year, yearly in crawl.groupby("year"):
        shards = sorted(yearly.shard.unique())
        weights = rng.multinomial(len(shards), np.full(len(shards), 1 / len(shards)), size=n_boot)
        for lang in ("all", "en", "ru", "other"):
            subset = yearly if lang == "all" else yearly.loc[yearly.lang.eq(lang)]
            fpr, tpr, bfpr, btpr = calibration[lang]
            for domain in ("all", *top):
                part = subset if domain == "all" else subset.loc[subset.domain.eq(domain)]
                raw = point = lo = hi = np.nan
                coverage = 0
                eff = 0.
                if len(part):
                    by_shard = part.groupby("shard")[["weighted", "weight"]].sum()
                    coverage = len(by_shard)
                    observed = by_shard.reindex(shards, fill_value=0).to_numpy()
                    q, denom = observed.sum(axis=0)
                    raw = q / denom
                    point = corrected(raw, fpr, tpr).item()
                    eff = float(denom**2 / np.square(part.weight).sum())
                    if coverage >= 2 and eff >= 8:
                        boot = weights @ observed
                        qboot = np.divide(boot[:, 0], boot[:, 1], out=np.full(n_boot, np.nan), where=boot[:, 1] > 0)
                        values = corrected(qboot, bfpr, btpr)
                        values = values[np.isfinite(values)]
                        if len(values) >= .8 * n_boot:
                            lo, hi = np.quantile(values, [.025, .975])
                key = {"year": year, "lang": lang, "domain": domain}
                result.append({**key, "n_docs": len(part), "raw_share": raw,
                               "corrected_share": point, "ci_low": lo, "ci_high": hi})
                diagnostics.append({**key, "n_shards": coverage, "effective_n": eff})
    return pd.DataFrame(result), pd.DataFrame(diagnostics), pd.DataFrame(cal_info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--crawl")
    ap.add_argument("--public", default="data/public.parquet")
    ap.add_argument("--splits", default="results/release_splits.csv")
    ap.add_argument("--weights", default="release/weights/detector.joblib")
    ap.add_argument("--encoders", default="release/weights/encoders")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--output", default="results/cc_share.csv")
    ap.add_argument("--scored")
    ap.add_argument("--calibration")
    args = ap.parse_args()
    if not args.crawl and not args.scored:
        ap.error("Требуется --crawl или --scored.")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    public = pd.read_parquet(args.public)
    groups = pd.read_csv(args.splits, dtype={"id": str, "group_id": str})
    test = public.merge(groups, on="id", validate="one_to_one").query("split == 'test'")
    if args.calibration:
        scores = pd.read_csv(args.calibration, dtype={"id": str})
        test = test.merge(scores[["id", "score", "pred"]], on="id", validate="one_to_one")
    else:
        test = score(test, args.weights, args.encoders, args.threads)
    if args.scored:
        crawl = pd.read_parquet(args.scored)
    else:
        crawl = score(pd.read_parquet(args.crawl), args.weights, args.encoders, args.threads)
    crawl.drop(columns="text", errors="ignore").to_parquet(output.with_suffix(".scores.parquet"), index=False)
    results, coverage, cal = estimate(crawl, test)
    results.to_csv(output, index=False, float_format="%.8f")
    coverage.to_csv(output.with_suffix(".diagnostics.csv"), index=False)
    cal.to_csv(output.with_suffix(".calibration.csv"), index=False)
    pooled, _, _ = estimate(crawl.assign(year=0), test)
    pooled.query("domain != 'all'").drop(columns="year").to_csv(
        output.with_suffix(".domains_pooled.csv"), index=False, float_format="%.8f")
    print(results.query("domain == 'all'").round(3).to_string(index=False))
