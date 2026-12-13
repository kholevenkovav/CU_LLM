import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STARTER = ("public.parquet", "baseline_tfidf.py", "evaluate.py",
           "sample_input.jsonl", "sample_predictions.csv")
STAGES = ("inputs", "baseline", "corpus", "methods", "data_card", "sources", "stress", "detector", "crawl", "report")
DEPENDENCIES = {
    "baseline": ("inputs",),
    "corpus": ("inputs",),
    "methods": ("corpus",),
    "data_card": ("corpus",),
    "sources": ("inputs",),
    "stress": ("methods", "sources"),
    "detector": ("inputs",),
    "crawl": ("detector",),
    "report": ("baseline", "stress", "crawl"),
}


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def locate(folder, name):
    path = folder / name
    if path.is_file():
        return path
    pattern = re.compile(rf"{re.escape(path.stem)}\s*\(\d+\){re.escape(path.suffix)}", re.IGNORECASE)
    matches = sorted(item for item in folder.iterdir() if item.is_file() and pattern.fullmatch(item.name))
    if len(matches) != 1:
        raise ValueError(f"{folder}: нужен {name}; подходящих копий: {len(matches)}")
    return matches[0]


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def to_jsonl(frame, path):
    frame[["id", "text"]].to_json(path, orient="records", lines=True, force_ascii=False)


class LogPaths:
    def __init__(self, work, inputs):
        labels = {ROOT: "CU_LLM"}
        for path, label in ((work, "work"), (inputs, "inputs")):
            relative = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else None
            labels.setdefault(path, f"{relative}" if relative else label)
        for path, label in (
            (Path(sys.executable), "python"),
            (Path(sys.prefix), "<Python>"),
            (Path(sys.base_prefix), "<Python>"),
            (Path.home(), "<home>"),
            (Path(tempfile.gettempdir()), "<tmp>"),
        ):
            labels.setdefault(path, label)

        self.replacements = {}
        for path, label in labels.items():
            if path == Path(path.anchor):
                continue
            for name in {str(path), path.as_posix()}:
                self.replacements[name.casefold()] = label
                self.replacements[name.replace("\\", "\\\\").casefold()] = label
        names = sorted(self.replacements, key=len, reverse=True)
        self.pattern = re.compile("|".join(map(re.escape, names)), re.IGNORECASE)

    def __call__(self, message):
        message = self.pattern.sub(
            lambda match: self.replacements.get(match.group().casefold(), "<локальный путь>"),
            str(message),
        )
        return re.sub(
            r"(?<![\w/\\>])(?:[A-Za-z]:[\\/]+|\\\\)[^\r\n\"'<>|]*",
            "<локальный путь>",
            message,
        )


class Run:
    def __init__(self, work, inputs, threads, log_paths):
        self.work = work
        self.originals = inputs
        self.threads = threads
        self.log_paths = log_paths
        self.inputs = work / "inputs"
        self.data = work / "data"
        self.cache = work / "cache"
        self.results = work / "results"
        self.release = self.results / "detector"
        self.study = self.results / "study"
        self.weights = work / "weights" / "detector.joblib"
        self.encoders = work / "weights" / "encoders"
        self.public = self.inputs / "public.parquet"
        self.pairs = self.data / "pairs.parquet"
        self.pair_scores = self.study / "judge_pairs.csv"
        self.flan = self.cache / "flan"
        self.pair_embeddings = self.cache / "embeddings" / "pairs.npz"
        self.markers = work / "steps"
        for folder in (self.inputs, self.data, self.cache, self.results, self.release,
                       self.study, self.weights.parent, self.markers, work / "logs"):
            folder.mkdir(parents=True, exist_ok=True)
        self.env = os.environ.copy()
        self.env.pop("HF_HUB_OFFLINE", None)
        self.env.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1",
                        HF_HOME=str(self.cache / "hf"), NLP_EVALUATOR=str(self.inputs / "evaluate.py"),
                        OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
                        MKL_NUM_THREADS=str(threads), TOKENIZERS_PARALLELISM="false",
                        NLP_THREADS=str(threads))

    def python(self, script, *args):
        path = ROOT / script
        command = [sys.executable, "-u", str(path), *map(str, args)]
        shown = subprocess.list2cmdline([self.log_paths(arg) for arg in command])
        print(shown, flush=True)
        with (self.work / "logs" / f"{self.stage}.log").open("a", encoding="utf-8") as log:
            log.write(shown + "\n")
            log.flush()
            with subprocess.Popen(command, cwd=self.work, env=self.env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as job:
                for line in job.stdout:
                    line = self.log_paths(line)
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                if job.wait():
                    raise subprocess.CalledProcessError(job.returncode, shown)

    def done(self, step):
        return (self.markers / f"{step}.json").exists()

    def step(self, step, action, outputs, *, rebuild_missing=False):
        marker = self.markers / f"{step}.json"
        if marker.exists():
            if all(path.is_file() and path.stat().st_size for path in outputs):
                print(f"{step}: уже готово", flush=True)
                return
            if not rebuild_missing:
                raise FileNotFoundError(f"{step}: результаты были удалены. Для нового прогона нужна другая папка --work.")
        started = time.monotonic()
        print(f"\n{step}", flush=True)
        action()
        for path in outputs:
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"{step}: отсутствует результат {path}")
        save_json(marker, {"seconds": round(time.monotonic() - started, 2),
                           "outputs": [str(path.relative_to(self.work)) for path in outputs]})

    def stage_inputs(self):
        import numpy as np
        import pandas as pd

        originals = {name: locate(self.originals, name) for name in STARTER}
        manifest = {name: {"source_name": file.name, "sha256": sha256(file)}
                    for name, file in originals.items()}
        manifest_path = self.inputs / "manifest.json"
        if self.done("inputs"):
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("Исходные файлы изменились. Для нового прогона нужна другая папка --work.")
            if any(not (self.inputs / name).is_file() or sha256(self.inputs / name) != item["sha256"]
                   for name, item in manifest.items()):
                raise ValueError(f"Изменились копии входных файлов: {self.inputs}")
            return

        def prepare():
            for name, source in originals.items():
                shutil.copyfile(source, self.inputs / name)
            public = pd.read_parquet(self.public)
            if not {"id", "text", "label", "lang", "url", "generator", "length"} <= set(public):
                raise ValueError("В public.parquet отсутствуют колонки задания.")
            if not public.id.map(lambda value: isinstance(value, str)).all() or public.id.duplicated().any():
                raise ValueError("В public.parquet нужны уникальные строковые id.")
            if set(public.label) != {0, 1} or not public.text.map(lambda value: isinstance(value, str)).all():
                raise ValueError("Проверьте метки и тексты в public.parquet.")
            sample_ids = []
            with (self.inputs / "sample_input.jsonl").open(encoding="utf-8-sig") as file:
                for line in file:
                    record = json.loads(line)
                    if not isinstance(record["id"], str) or not isinstance(record["text"], str):
                        raise ValueError("В sample_input.jsonl нужны строковые id и text.")
                    sample_ids.append(record["id"])
            sample = pd.read_csv(self.inputs / "sample_predictions.csv", dtype={"id": str}, keep_default_na=False)
            check_predictions(sample, sample_ids, np)
            to_jsonl(public, self.data / "public.jsonl")
            save_json(manifest_path, manifest)
            print(f"public: {len(public)} документов, из них {int(public.label.sum())} LLM. Пример: {len(sample)} строк.")

        self.step("inputs", prepare, [manifest_path, self.data / "public.jsonl"])

    def official(self, predictions, output, labels=None):
        self.python(self.inputs / "evaluate.py", "--labels", labels or self.public,
                    "--predictions", predictions, "--out", output)

    def stage_baseline(self):
        baseline = self.inputs / "baseline_tfidf.py"
        model = self.weights.parent / "baseline_public.pkl"
        predictions = self.results / "baseline_public.csv"
        self.step("baseline_train", lambda: self.python(baseline, "train", "--public", self.public,
                                                        "--model", model), [model])
        self.step("baseline_predict", lambda: self.python(baseline, "predict", "--model", model,
                                                           "--input", self.data / "public.jsonl",
                                                           "--output", predictions), [predictions])
        output = self.results / "baseline_public.json"
        self.step("baseline", lambda: self.official(predictions, output), [output])

    def stage_corpus(self):
        from build_pairs import SOURCE, SOURCE_SHA256

        raw = self.data / "llmtrace_raw.jsonl"

        def download():
            import requests
            from requests.adapters import HTTPAdapter
            from urllib3.util.retry import Retry

            temp = raw.with_suffix(".part")
            retry = Retry(total=3, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
            with requests.Session() as session:
                session.mount("https://", HTTPAdapter(max_retries=retry))
                with session.get(SOURCE, stream=True, timeout=(30, 180)) as response:
                    response.raise_for_status()
                    size = response.headers.get("Content-Length")
                    read = 0
                    next_message = 32 * 2**20
                    with temp.open("wb") as file:
                        for chunk in response.iter_content(chunk_size=2**20):
                            file.write(chunk)
                            read += len(chunk)
                            if read >= next_message:
                                print(f"LLMTrace: {read / 2**20:.0f} MiB", flush=True)
                                next_message += 32 * 2**20
                    if size is not None and read != int(size):
                        raise OSError("LLMTrace: размер загрузки не совпал с Content-Length.")
            if sha256(temp) != SOURCE_SHA256:
                raise OSError("LLMTrace: загрузка не совпала с SHA-256 исходника.")
            temp.replace(raw)

        external = self.data / "llmtrace_pairs.parquet"
        if not (self.done("llmtrace_pairs") and external.is_file() and external.stat().st_size):
            self.step("download_llmtrace", download, [raw], rebuild_missing=True)
        self.step("llmtrace_pairs", lambda: self.python("build_pairs.py", "--source", raw,
                                                        "--output", external), [external])
        audit = self.study / "corpus_audit.csv"
        self.step("corpus", lambda: self.python("study.py", "--prepare", "--public", self.public,
                                                "--pairs", external, "--output-pairs", self.pairs,
                                                "--results", self.study), [self.pairs, audit])

    def judge(self, data, name):
        output = self.study / f"{name}.csv"
        self.step(name, lambda: self.python("judge.py", "--dataset", data, "--output", output,
                                            "--folder", self.flan, "--threads", self.threads), [output])
        return output

    def study_args(self):
        return ("--public", self.public, "--output-pairs", self.pairs, "--results", self.study,
                "--pairs-judge", self.pair_scores, "--public-judge", self.study / "judge_public.csv",
                "--pairs-embeddings", self.pair_embeddings, "--public-embeddings",
                self.cache / "embeddings" / "public.npz", "--encoders", self.encoders,
                "--threads", self.threads)

    def stage_methods(self):
        self.judge(self.pairs, "judge_pairs")
        self.judge(self.public, "judge_public")
        tables = [self.study / name for name in ("research_metrics.csv", "public_comparison.csv")]
        self.step("study_models", lambda: self.python("study.py", *self.study_args()), tables)
        for method in ("embedding", "style", "judge", "tfidf", "confounds"):
            output = self.study / f"official_public_{method}.json"
            self.step(f"official_public_{method}",
                      lambda: self.official(self.study / f"public_{method}.csv", output), [output])
        control = self.study / "matched_control.csv"
        self.step("methods", lambda: self.python("matched_control.py", "--pairs", self.pairs,
                                                 "--data", self.data / "pairs_control.parquet",
                                                 "--results", control, "--encoders", self.encoders,
                                                 "--judge-dir", self.flan, "--threads", self.threads), [control])

        if self.done("methods"):
            self.stage_data_card()

    def stage_data_card(self):
        from make_report import write_data_card
        write_data_card(self.work)

    def stage_sources(self):
        import pandas as pd

        web = self.data / "own_sources.parquet"
        audit = self.results / "wet_sources_downloads.csv"
        coverage = self.results / "wet_sources_coverage.csv"
        uploaded = self.originals / web.name

        def collect_sources():
            if uploaded.is_file():
                frame = pd.read_parquet(uploaded)
                required = {"id", "text", "year", "lang", "url", "shard", "domain"}
                if not required.issubset(frame) or frame.empty or not frame.year.isin([2020, 2021]).all():
                    raise ValueError("own_sources.parquet: ожидались непустые WET-данные за 2020 и 2021 годы.")
                if not frame.lang.isin(["ru", "en"]).all():
                    raise ValueError("own_sources.parquet: поддерживаются языки ru и en.")
                shutil.copyfile(uploaded, web)
                audit.write_text("status\nuploaded\n", encoding="utf-8")
            elif web.is_file() and self.done("own_sources"):
                audit.write_text("status\nexisting\n", encoding="utf-8")
            else:
                self.python("collect_cc.py", "--sources", "--allow-partial", "--shards", 3, "--per-lang", 200,
                            "--workers", 3, "--cache", self.cache / "wet", "--output", web, "--audit", audit)
            counts = pd.read_parquet(web).groupby(["year", "lang"]).agg(
                n_docs=("id", "size"), n_shards=("shard", "nunique"))
            expected = pd.MultiIndex.from_product([[2020, 2021], ["en", "ru"]], names=["year", "lang"])
            counts = counts.reindex(expected, fill_value=0)
            counts.to_csv(coverage)
            print(counts.to_string(), flush=True)

        self.step("sources", collect_sources, [web, audit, coverage])
        if pd.read_parquet(web, columns=["id"]).empty:
            (self.markers / "sources.json").unlink(missing_ok=True)

    def stage_stress(self):
        import pandas as pd

        def generate(source, name, kind, *args):
            output = self.data / f"{name}.parquet"
            self.step(name, lambda: self.python("generate_local.py", "--kind", kind, "--sources", source,
                                                "--output", output, "--cache", self.cache / "generation", *args),
                      [output, output.with_suffix(".audit.csv")])
            return output

        web = self.data / "own_sources.parquet"
        own = generate(web, "own_web_pairs", "pairs", "--per-lang", 16, "--max-tokens", 165)
        ood = self.data / "ood_sources.parquet"
        self.step("ood_sources", lambda: self.python("collect_ood.py", "--output", ood, "--per-domain", 16), [ood])
        ood_pairs = generate(ood, "ood_pairs", "ood", "--max-tokens", 165)
        common = ("--pairs", self.pairs, "--pairs-embeddings", self.pair_embeddings,
                  "--encoders", self.encoders, "--judge-dir", self.flan, "--threads", self.threads)
        domains = self.study / "extra_domains.csv"
        self.step("extra_domains", lambda: self.python("extra_domains.py", *common, "--pair-judge", self.pair_scores, "--public", self.public,
                                                       "--extra", own, ood_pairs, "--output", domains), [domains])
        external = self.study / "ru_hard_metrics.csv"
        self.step("external_stress", lambda: self.python("external_stress.py", *common, "--pair-judge", self.pair_scores, "--public", self.public,
                                                         "--source-cache", self.cache / "ruhard", "--results", self.study,
                                                         "--data", self.data / "ru_hard_stress.parquet"), [external])

        candidates = self.data / "stress_sources.parquet"
        def select_stress():
            pairs = pd.read_parquet(self.pairs).query("split == 'test' and 140 <= length <= 700")
            selected = pairs.sort_values("id").groupby(["lang", "label"]).head(12)
            selected.to_parquet(candidates, index=False)

        self.step("stress_sources", select_stress, [candidates])
        stress = generate(candidates, "rewrites", "stress", "--max-tokens", 180)
        stress_judge = self.judge(stress, "judge_rewrites")
        self.step("stress_transitions", lambda: self.python("study.py", *self.study_args(), "--stress", stress,
                                                            "--stress-judge", stress_judge, "--stress-only"),
                  [self.study / "stress_transitions.csv", self.study / "rewrite_metrics.csv"])
        edits = self.data / "human_origin_edits.parquet"
        self.step("stress", lambda: self.python("human_edit.py", *common, "--pairs-judge", self.pair_scores, "--output", edits,
                                                "--metrics", self.study / "human_edits.csv", "--local-qwen",
                                                "--edit-cache", self.cache / "generation" / "human_qwen.jsonl"), [edits])

    def stage_detector(self):
        import numpy as np
        import pandas as pd

        self.step("train_detector", lambda: self.python("release/train.py", "--public", self.public,
                                                       "--weights", self.weights, "--encoders", self.encoders,
                                                       "--cache", self.cache / "release", "--results", self.release,
                                                       "--threads", self.threads, "--logo"),
                  [self.weights, self.release / "splits.csv", self.release / "test_predictions.csv",
                   self.release / "selection.json", self.release / "logo.csv", self.release / "comparison.csv"])
        audit = self.release / "official_test.json"
        self.step("detector_audit", lambda: self.python("release/audit.py", "--public", self.public,
                                                       "--predictions", self.release / "test_predictions.csv",
                                                       "--splits", self.release / "splits.csv", "--evaluator",
                                                       self.inputs / "evaluate.py", "--out", self.release), [audit])
        common = ("--weights", self.weights, "--encoders", self.encoders, "--threads", self.threads)
        def predict(source, name, ids):
            output = self.release / f"{name}.csv"
            def predict_and_check():
                self.python("release/predict.py", *common, "--input", source, "--output", output)
                check_predictions(pd.read_csv(output, dtype={"id": str}, keep_default_na=False), ids, np)
            self.step(name, predict_and_check, [output])
            return output

        predict(self.inputs / "sample_input.jsonl", "sample",
                pd.read_csv(self.inputs / "sample_predictions.csv", dtype={"id": str}).id.tolist())
        full = predict(self.data / "public.jsonl", "detector_public", pd.read_parquet(self.public, columns=["id"]).id.tolist())
        output = self.release / "official_public.json"
        self.step("detector_official_public", lambda: self.official(full, output), [output])
        benchmark = self.release / "benchmark.json"
        self.step("detector", lambda: self.python("release/verify.py", *common, "--public", self.public,
                                                 "--output", benchmark), [benchmark])

    def stage_crawl(self):
        import pandas as pd

        crawl = self.data / "cc_2018_2026.parquet"
        audit = self.results / "wet_crawl_downloads.csv"
        self.step("crawl_partial_data", lambda: self.python(
            "collect_cc.py", "--allow-partial", "--shards", 4, "--per-lang", 200, "--take-per-lang", 80,
            "--workers", 4, "--cache", self.cache / "wet", "--output", crawl, "--audit", audit,
        ), [crawl, audit])
        sample = pd.read_parquet(crawl, columns=["year", "lang", "shard"])
        levels = pd.MultiIndex.from_product([range(2018, 2027), ["en", "ru", "other"]], names=["year", "lang"])
        counts = sample.groupby(["year", "lang"]).agg(n_docs=("shard", "size"), n_shards=("shard", "nunique"))
        counts.reindex(levels, fill_value=0).to_csv(self.results / "wet_crawl_coverage.csv")
        if sample.empty:
            (self.markers / "crawl_partial_data.json").unlink(missing_ok=True)
            raise RuntimeError("Ни один годовой шард не доступен. Журнал и готовые результаты сохранены.")
        table = self.results / "cc_share.csv"
        args = ("--crawl", crawl, "--public", self.public, "--splits", self.release / "splits.csv",
                "--calibration", self.release / "detector_public.csv")
        self.step("crawl_scores", lambda: self.python("cc_share.py", *args, "--weights", self.weights,
                                                     "--encoders", self.encoders, "--threads", self.threads,
                                                     "--output", table), [table, table.with_suffix(".scores.parquet")])
        topics = self.results / "cc_topics.csv"
        self.step("crawl", lambda: self.python("cc_topics.py", *args, "--scores",
                                               table.with_suffix(".scores.parquet"), "--output", topics), [topics])

    def stage_report(self):
        from make_report import write_report
        self.step("report", lambda: write_report(self.work), [self.work / "REPORT.md", self.work / "DATA_CARD.md"])

    def execute(self, stage):
        for dependency in DEPENDENCIES.get(stage, ()):
            if not self.done(dependency):
                self.execute(dependency)
        self.stage = stage
        getattr(self, f"stage_{stage}")()


def check_predictions(frame, ids, np):
    if (list(frame.columns) != ["id", "score", "pred"] or frame.id.duplicated().any()
            or len(ids) != len(frame) or set(ids) != set(frame.id)
            or not np.isfinite(frame.score).all() or not frame.pred.isin([0, 1]).all()):
        raise ValueError("Нарушен формат предсказаний: id,score,pred.")


def main():
    parser = argparse.ArgumentParser(description="Воспроизведение экспериментов NLP на CPU")
    parser.add_argument("stage", nargs="?", choices=("colab", "full", *STAGES), default="colab")
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads должен быть положительным")
    work = args.work.resolve()
    inputs = args.inputs.resolve()
    log_paths = LogPaths(work, inputs)
    run = None
    try:
        run = Run(work, inputs, args.threads, log_paths)
        run.execute("inputs")
        if args.stage == "colab":
            targets = ("baseline", "methods", "sources")
        elif args.stage == "full":
            targets = ("baseline", "methods", "sources", "detector", "crawl", "stress", "report")
        else:
            targets = () if args.stage == "inputs" else (args.stage,)
        for stage in targets:
            run.execute(stage)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        stage = getattr(run, "stage", "inputs")
        print(log_paths(f"Этап {stage}: {error}\nЛоги: {work / 'logs'}"), file=sys.stderr)
        raise SystemExit(1) from None
    except Exception:
        print(log_paths(traceback.format_exc()), file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
