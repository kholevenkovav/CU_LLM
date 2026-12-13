# Детектор сгенерированного текста

Детектор возвращает скор и бинарную метку для каждого текста. В исследовании сравниваются символьный TF-IDF, детектор на стилевых признаках, E5 с логистической регрессией и zero-shot судья FLAN-T5. Итоговый ансамбль выбран на валидации с разбиением по группам.

## Материалы

- [Отчёт](work/REPORT.md) и [карточка данных](work/DATA_CARD.md).
- [Корпус RU/EN-пар](work/data/pairs.parquet).
- [Оценки по Common Crawl](work/results/cc_share.csv) и [покрытие по годам и языкам](work/results/wet_crawl_coverage.csv).
- [Открытые источники и предобученные веса](SOURCES.md).
- [Оценка итогового детектора на отложенных группах public](work/results/detector/official_test.json).
- [Замер на 3 000 текстах](work/results/detector/benchmark.json).
- [Файлы самопроверки](work/results/detector/submission_check).
- [Блокнот Colab](CU_LLM_Colab.ipynb).

## Итоговые веса

[Скачать архив с итоговыми весами на Яндекс Диске](https://disk.yandex.ru/d/6SpI398KqwaQmw).

В архиве сдачи сохраняются пути `work/weights/detector.joblib` и `work/weights/encoders/ru/`. Состав энкодеров записан в `work/results/detector/selection.json`. Содержимое архива распаковывается в корень репозитория рядом с `run_all.py`.

## Получение разметки

Проверенная версия Python 3.12. Разметка выполняется на CPU и использует подготовленные веса локально. CUDA и GPU не нужны. В журнале замера указаны время двух прогонов и максимальное расхождение скоров. Условие ограничивает время одного прогона на 3 000 текстах 30 минутами и допускает до 64 ГБ RAM.

```bash
python -m pip install -r requirements.txt
python release/predict.py --input input.jsonl --output predictions.csv --weights work/weights/detector.joblib --encoders work/weights/encoders
```

Входной JSONL в UTF-8 содержит `id` и `text`. Выходной CSV содержит `id,score,pred`. На каждый входной идентификатор приходится одна строка. `pred=1` обозначает прогноз LLM. Больший `score` сильнее указывает на текст LLM. Для проверки формата используется `sample_input.jsonl` из материалов задания.

## Самопроверка

Разметка примера из задания:

```bash
python release/predict.py --input sample_input.jsonl --output sample_check.csv --weights work/weights/detector.joblib --encoders work/weights/encoders
```

Метрики официального оценщика по предсказаниям на всём public:

```bash
python evaluate.py --labels public.parquet --predictions work/results/detector/detector_public.csv
```

При самопроверке проверены 20 входных примеров и 4 113 документов public. Официальный оценщик на свежих предсказаниях по всему public выдал PR-AUC 0,9765 и F1 0,9243. Метрики по отложенным документам приведены отдельно в [отчёте](work/REPORT.md).

## Воспроизведение исследования

Пять файлов задания передаются через `--inputs`: `public.parquet`, `baseline_tfidf.py`, `evaluate.py`, `sample_input.jsonl` и `sample_predictions.csv`. Каталог результатов по умолчанию называется `work`. Первый прогон скачивает публичные данные и предобученные веса.

```bash
python run_all.py full --inputs . --work work_fresh
```

Длинные тексты обрабатываются по ограниченным фрагментам. Для детектора признаки строятся по тексту. URL public участвуют в группировке при разбиении. Для исследовательских методов пороги выбираются на валидационной части внешнего корпуса. Для итогового детектора public разбит на группы для обучения, валидации и теста. Официальный бейзлайн переобучается на всём public, поэтому его оценка на этом же файле приведена как проверка запуска.

При HTTP 503 сборщик Common Crawl пробует запасные шарды. Фактическое покрытие определяется сохранённой таблицей и журналом загрузок. Срезы, для которых данных нет, остаются пропусками.

В ранних логах `CU_LLM/` использовалось как условное имя корня проекта. Команды выполняются из фактического корня репозитория. имя папки на диске может быть любым.
