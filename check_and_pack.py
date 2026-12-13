import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_csv(path, expected):
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["id", "score", "pred"]:
            raise ValueError(f"{path.name}: ожидаются колонки id,score,pred.")
        rows = list(reader)
    ids = {row["id"] for row in rows}
    if len(rows) != len(expected) or ids != set(expected):
        raise ValueError(f"{path.name}: входные и выходные ID различаются или повторяются.")
    for row in rows:
        if not math.isfinite(float(row["score"])) or row["pred"] not in {"0", "1"}:
            raise ValueError(f"{path.name}: некорректный score или pred.")
    print(f"{path.name}: проверено {len(rows)} строк.", flush=True)


def verify(project, work, fresh_public):
    inputs = work / "inputs"
    detector = work / "results/detector"
    sample = inputs / "sample_input.jsonl"
    labels = inputs / "public.parquet"
    output = detector / "submission_check"
    output.mkdir(parents=True, exist_ok=True)
    def predict(source, target):
        subprocess.run(
            [sys.executable, "-u", str(project / "release/predict.py"), "--input", str(source),
             "--output", str(target), "--weights", str(work / "weights/detector.joblib"),
             "--encoders", str(work / "weights/encoders")],
            check=True,
        )

    predict(sample, output / "sample.csv")
    sample_ids = [json.loads(line)["id"] for line in sample.read_text(encoding="utf-8-sig").splitlines()
                  if line.strip()]
    check_csv(output / "sample.csv", sample_ids)
    public = detector / "detector_public.csv"
    public_ids = pd.read_parquet(labels, columns=["id"]).id.tolist()
    if fresh_public:
        public = output / "predictions.csv"
        public_jsonl = output / "public.jsonl"
        frame = pd.read_parquet(labels, columns=["id", "text"])
        frame.to_json(public_jsonl, orient="records", lines=True, force_ascii=False)
        try:
            predict(public_jsonl, public)
        finally:
            public_jsonl.unlink(missing_ok=True)
    else:
        print("Проверяется сохранённая разметка всего public из этапа detector.", flush=True)
    check_csv(public, public_ids)
    subprocess.run(
        [sys.executable, "-u", str(inputs / "evaluate.py"), "--labels", str(labels),
         "--predictions", str(public), "--out", str(output / "official_public.json")],
        check=True,
    )
    bench = read_json(detector / "benchmark.json")
    times = bench["seconds"]
    if (bench["n_docs"] != 3000 or len(times) != 2 or max(times) > 1800
            or not bench["same_pred"] or bench["max_score_delta"] > 1e-3):
        raise ValueError("benchmark.json: предел времени или повторяемости не подтверждён.")
    print(f"3000 текстов: {times[0]:.1f} и {times[1]:.1f} с, "
          f"разница скоров {bench['max_score_delta']:.6g}.", flush=True)


def package(project, work, destination):
    selection = read_json(work / "results/detector/selection.json")
    weights = [work / "weights/detector.joblib"]
    for name in selection["encoders"]:
        folder = "xlm" if name == "xlm_repr" else name
        names = ["config.json", "tokenizer.json", "repr.onnx" if name == "xlm_repr" else "model.onnx"]
        weights.extend(work / "weights/encoders" / folder / filename for filename in names)
    required = [
        project / "run_all.py", project / "release/predict.py", project / "README.md",
        work / "REPORT.md", work / "DATA_CARD.md", work / "data/pairs.parquet",
        work / "results/cc_share.csv",
    ]
    for path in [*weights, *required]:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Отсутствует обязательный файл {path.name}.")

    temporary = destination.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        def include(path, relative):
            archive.write(path, "CU_LLM/" + relative.as_posix())

        for path in sorted([*project.glob("*.py"), *(project / "release").glob("*.py")]):
            if path.name not in {"baseline_tfidf.py", "evaluate.py", Path(__file__).name}:
                include(path, path.relative_to(project))
        for filename in ("README.md", "SOURCES.md", "requirements.txt", ".gitignore"):
            path = project / filename
            if path.is_file():
                include(path, Path(filename))
        for filename in ("REPORT.docx", "REPORT.pdf", "DATA_CARD.docx", "DATA_CARD.pdf"):
            path = project / filename
            if not (work / filename).is_file() and path.is_file():
                include(path, Path("work") / filename)
        for folder in ("results", "logs", "steps", "cache/generation"):
            for path in sorted((work / folder).rglob("*")):
                if path.is_file() and path.suffix not in {".tmp", ".part", ".incomplete"}:
                    include(path, Path("work") / path.relative_to(work))
        for path in sorted((work / "data").glob("*")):
            if path.is_file() and path.name not in {"llmtrace_raw.jsonl", "public.jsonl"} and path.suffix in {".parquet", ".csv"}:
                include(path, Path("work") / path.relative_to(work))
        for filename in ("REPORT.md", "DATA_CARD.md", "REPORT.pdf", "DATA_CARD.pdf",
                         "REPORT.docx", "DATA_CARD.docx", "inputs/manifest.json"):
            path = work / filename
            if path.is_file():
                include(path, Path("work") / filename)
        baseline = work / "weights/baseline_public.pkl"
        if baseline.is_file():
            weights.append(baseline)
        for path in weights:
            include(path, Path("work") / path.relative_to(work))
    temporary.replace(destination)
    print(f"{destination.name}: {destination.stat().st_size / 2**20:.1f} МБ", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Самопроверка детектора и единый архив")
    parser.add_argument("action", choices=("check", "zip"))
    parser.add_argument("--fresh-public", action="store_true")
    parser.add_argument("--project", type=Path)
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    project = (args.project or (Path(".") if Path("run_all.py").is_file() else Path("CU_LLM"))).resolve()
    work = (args.work or project / "work").resolve()
    if args.action == "check":
        verify(project, work, args.fresh_public)
    else:
        package(project, work, Path("CU_LLM_submission.zip"))


if __name__ == "__main__":
    main()
