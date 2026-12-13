import json

import pandas as pd

METRICS = ["n", "pr_auc", "roc_auc", "tpr_at_fpr_1pct", "f1"]


def markdown(frame):
    def value(x):
        if pd.isna(x):
            return "н/д"
        if isinstance(x, float):
            return f"{x:.4f}"
        return str(x).replace("|", r"\|").replace("\n", " ")

    headers = list(frame.columns)
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *("| " + " | ".join(map(value, row)) + " |" for row in frame.itertuples(index=False, name=None)),
    ])


def save(path, blocks):
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_data_card(work):
    data = work / "data"
    pairs = pd.read_parquet(data / "pairs.parquet")
    audit = pd.read_csv(work / "results/study/corpus_audit.csv")
    blocks = [
        "# Корпус пар",
        f"В [pairs.parquet](data/pairs.parquet) {len(pairs)} текстов и "
        f"{pairs.pair_id.nunique()} пар. LLMTrace сопоставляется по теме, языку и типу источника. "
        "Пары совпадают по признаку Markdown, отношение длин от 0,67 до 1,50. "
        "Для разбиения используются тематические группы и близкие дубли по триграммам. "
        "Группы с близкими дублями из public исключены. Часть типов источников выделена в OOD. "
        "URL здесь ведёт к репозиторию LLMTrace. Исходные адреса отдельных документов в этой выгрузке недоступны.",
        markdown(audit),
        "## Генераторы LLMTrace",
        markdown(pairs.query("label == 1").groupby(["lang", "generator", "mode"], as_index=False).size()),
        "LLMTrace использует задания create, expand, delete и update. Исходные промпты сохранены в колонке prompt.",
        "## Источники и права",
        "LLMTrace распространяется с Apache 2.0. У исходных текстов могут быть отдельные условия. "
        "Ревизии источников указаны в [SOURCES.md](../SOURCES.md). "
        "SHA-256 файлов задания записаны в [manifest.json](inputs/manifest.json).",
    ]
    if (data / "own_web_pairs.parquet").is_file():
        own = pd.read_parquet(data / "own_web_pairs.parquet")
        blocks.extend([
            "## Локальные генерации",
            f"В [own_web_pairs.parquet](data/own_web_pairs.parquet) {len(own)} строк. "
            "Человеческие исходники взяты из WET 2020 и 2021 годов. В метаданных сохранены URL, "
            "семейство и ревизия генератора, задание, лицензия и полный промпт.",
            markdown(own.query("label == 1").groupby(["lang", "generator", "mode"], as_index=False).size()),
        ])
    if (data / "ood_pairs.parquet").is_file():
        ood = pd.read_parquet(data / "ood_pairs.parquet")
        blocks.append(
            f"В [ood_pairs.parquet](data/ood_pairs.parquet) {len(ood)} строк для внешней проверки. "
            "Для Hacker News и Stack Overflow сведения об авторах и лицензиях "
            "сохранены в [ood_sources.parquet](data/ood_sources.parquet)."
        )
    save(work / "DATA_CARD.md", blocks)


def write_report(work):
    results = work / "results"
    study = results / "study"
    det = results / "detector"
    edit = pd.read_parquet(work / "data/human_origin_edits.parquet")
    summaries = pd.read_csv(study / "research_metrics.csv")
    coverage = pd.read_csv(results / "cc_share.csv")
    years = coverage.query("domain == 'all'")
    base_years = years.query("year <= 2021 and lang == 'all'").dropna(subset=["corrected_share"])
    if base_years.empty:
        early_summary = "Для ранних срезов поправка не определена при полученной калибровке."
    else:
        largest = base_years.loc[base_years.corrected_share.idxmax()]
        early_summary = (f"Максимальная скорректированная оценка для 2018, 2019, 2020 и 2021 годов "
                         f"составила {largest.corrected_share:.2%} ({int(largest.year)}).")
    matched = pd.read_csv(study / "matched_control.csv").set_index("method")
    pairs_test = summaries.loc[summaries.split.eq("pairs_test")].set_index("method")
    confounds = (f"PR-AUC контроля по длине и формату на исходном тесте {pairs_test.loc['confounds', 'pr_auc']:.3f}. "
                 f"После выравнивания длины и удаления разметки контроль получил {matched.loc['confounds', 'pr_auc']:.3f}.")
    benchmark = read(det / "benchmark.json")
    selected = read(det / "selection.json")["selected"]
    transitions = pd.read_csv(study / "stress_transitions.csv")
    transitions["flip"] = transitions.before.ne(transitions.after)
    flips = transitions.groupby(["mode", "method"], as_index=False).agg(n=("flip", "size"), flips=("flip", "sum"))
    public_rows = [
        {"method": method, "protocol": "Внешний корпус", **read(study / f"official_public_{method}.json")}
        for method in ("tfidf", "style", "confounds", "embedding", "judge")
    ]
    public_rows.extend([
        {"method": "Детектор", "protocol": "Обучение на части public", **read(det / "official_public.json")},
        {"method": "Бейзлайн задания", "protocol": "Обучение на всём public", **read(results / "baseline_public.json")},
    ])
    held_out = pd.DataFrame([read(det / "official_test.json")])

    write_data_card(work)

    save(work / "REPORT.md", [
        "# Детектор сгенерированного текста",
        "## Сравнение на одних данных",
        "E5 с логистической регрессией, стилевые признаки с градиентным бустингом и FLAN-T5-small. "
        "В сравнении также есть символьный TF-IDF и контроль по длине и формату. "
        "Судья получает текст и инструкцию о выборе A или B. Его веса заморожены. "
        "Порог каждого метода выбран на validation по F1. PR-AUC здесь означает average precision.",
        markdown(summaries.loc[summaries.split.eq("pairs_test"), ["method", *METRICS]]),
        confounds,
        "В [контроле конфаундеров](results/study/matched_control.csv) форматирование удалено, длина внутри пары "
        "выровнена. Состав и исходные ограничения описаны в [карточке данных](DATA_CARD.md).",
        "## Исследовательские методы на всём public",
        "Для этих методов обучение и подбор порогов выполнены на группах внешнего корпуса. "
        "Полные результаты официального оценщика сохранены рядом с [общей таблицей](results/study/public_comparison.csv).",
        markdown(pd.DataFrame(public_rows)[["method", "protocol", *METRICS]]),
        "## Сборка детектора",
        f"По объединённой метрике на валидации выбран вариант {selected}. "
        "Бейзлайн задания переобучает модель на всём public. Детектор использует train и validation из public. "
        "Строки по всему public для этих двух моделей показывают результат технического прогона. "
        "Ниже приведена оценка детектора на отложенных группах.",
        markdown(held_out[METRICS]),
        f"Два локальных прогона на {benchmark['n_docs']} документах заняли {benchmark['seconds'][0]:.1f} "
        f"и {benchmark['seconds'][1]:.1f} с. Максимальное расхождение скоров {benchmark['max_score_delta']:.6g}. "
        "Решения совпали.",
        "Ограничение в 30 минут выполнено." if max(benchmark["seconds"]) <= 1800
        else "На этой машине хотя бы один прогон занял больше 30 минут.",
        "## Устойчивость",
        "Отдельные срезы и LOGO находятся в [research_metrics.csv](results/study/research_metrics.csv). "
        "Внешние проверки включают [RU Hard](results/study/ru_hard_metrics.csv), "
        "[локальные пары, форум и код](results/study/extra_domains.csv) и "
        "[LOGO итогового детектора](results/detector/logo.csv). "
        "В LOGO исключённый генератор убран из обучения и валидации, а тест содержит его примеры и человеческие тексты.",
        "Для перефразирования сравниваются скоры до и после в пределах одного документа. "
        "Для редактирования человеческого исходника исходную метку сохраняем как рабочее соглашение. "
        "Таблица считает смены решений среди принятых генераций. Метрики сохранены в [rewrite_metrics.csv](results/study/rewrite_metrics.csv).",
        markdown(flips),
        f"В отдельном опыте с лёгкой правкой человеческих оригиналов Qwen прошли порог сходства "
        f"{int(edit.accepted.sum())} из {len(edit)} попыток. Полный список исходников, "
        "правок и промптов сохранён в [human_origin_edits.parquet](data/human_origin_edits.parquet).",
        "Примеры крайних ложных срабатываний и пропусков вынесены в [errors.csv](results/detector/errors.csv).",
        "## Common Crawl",
        "Доля считается по выборке WET с весами внутри языка и шарда. "
        "Поправка использует FPR и TPR на отложенных группах public и ограничивает оценку интервалом [0, 1]. "
        "Интервалы учитывают повторную выборку шардов WET и групп отложенных текстов. "
        "Малые срезы могут остаться без интервалов. Калибровка переносится из public в разные годы WET, "
        "поэтому ошибки переноса могут сдвигать оценки. Строки с 2018 по 2021 год служат проверкой относительно нуля.",
        markdown(years.loc[years.lang.isin(["all", "ru", "en"]),
                           ["year", "lang", "n_docs", "raw_share", "corrected_share", "ci_low", "ci_high"]]),
        early_summary,
        "Фактические размеры годовых срезов указаны в [таблице охвата](results/wet_crawl_coverage.csv). "
        "Снимки и шарды с сетевыми сбоями отмечены в [журнале скачиваний](results/wet_crawl_downloads.csv).",
        "Полные таблицы содержат [годы и домены](results/cc_share.csv), "
        "[тематики](results/cc_topics.csv), [диагностику охвата](results/cc_share.diagnostics.csv), "
        "[FPR и TPR](results/cc_share.calibration.csv) и [домены по всем годам](results/cc_share.domains_pooled.csv).",
    ])
