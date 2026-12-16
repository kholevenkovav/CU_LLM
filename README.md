# Детектор сгенерированного текста

Для разметки нового файла достаточно [кода детектора](release/predict.py), готовых весов и входного JSONL. Детектор работает на CPU. Обучение, Colab, сбор Common Crawl и запуск `run_all.py` для проверки не требуются.

## Проверка на своём файле

### 1. Код и веса

Скачать репозиторий через Code → Download ZIP и распаковать или выполнить команду ниже.

```bash
git clone https://github.com/kholevenkovav/CU_LLM.git
```

Все дальнейшие команды выполняются из папки с `run_all.py`, `release` и `work`. После клонирования перейти в неё командой `cd CU_LLM`. При скачивании ZIP папка обычно называется `CU_LLM-main`.

[Скачать my_submission.zip с весами](https://disk.yandex.ru/d/6SpI398KqwaQmw). Распаковать архив отдельно. Из него скопировать только папку `weights`, расположенную внутри `work`, в папку `work` репозитория. В архиве сохранена более ранняя версия отчёта и таблиц Common Crawl. Актуальные результаты находятся на GitHub.

Проверить расположение четырёх файлов относительно корня репозитория.

```text
work/weights/detector.joblib
work/weights/encoders/ru/model.onnx
work/weights/encoders/ru/tokenizer.json
work/weights/encoders/ru/config.json
```

### 2. Зависимости

Для разметки на CPU в чистой среде Python 3.12 достаточно следующего набора из `requirements.txt`.

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0 scikit-learn==1.8.0 joblib==1.5.3 threadpoolctl==3.6.0 datasketch==1.7.0 onnxruntime==1.23.2 tokenizers==0.21.4
```

После установки и копирования весов разметка работает локально. Для оценки на размеченном Parquet дополнительно нужны pandas и pyarrow, команда приведена ниже.

### 3. Разметка

Положить `input.jsonl` рядом с `run_all.py` или указать путь к файлу в `--input`. Формат входа UTF-8, один JSON-объект на строку. Поле `id` должно быть уникальной строкой, поле `text` содержит текст документа. Для быстрой проверки можно сохранить следующие две строки в `input.jsonl`.

```jsonl
{"id":"ru-01","text":"В субботу библиотека откроется в десять утра."}
{"id":"en-02","text":"The library opens at ten on Saturday."}
```

```bash
python release/predict.py --input input.jsonl --output predictions.csv --weights work/weights/detector.joblib --encoders work/weights/encoders --threads 4
```

В конце программа печатает число обработанных документов. Для примера выше это `2`. В корне появится `predictions.csv` с заголовком `id,score,pred` и двумя строками в порядке входа. Для другого файла достаточно заменить пути в `--input` и `--output`. Оба пути к весам нужно оставить в команде.

| Поле | Смысл |
|---|---|
| `id` | Идентификатор входного документа |
| `score` | Чем выше значение, тем сильнее признаки генерации. Скор может быть отрицательным |
| `pred` | 1 при достижении порога из весов, иначе 0. Класс 1 соответствует LLM |

В [двух замерах на CPU](work/results/detector/benchmark.json) обработка 3 000 документов заняла 119,5 и 121,0 секунды. В одной среде скоры и метки совпали. Лимит задания на один прогон составляет 30 минут. Время зависит от процессора и длины текстов.

## Дополнительные проверки по материалам задания

### Пример из 20 документов

Положить исходный `sample_input.jsonl` из задания в корень репозитория и выполнить команду.

```bash
python release/predict.py --input sample_input.jsonl --output sample_check.csv --weights work/weights/detector.joblib --encoders work/weights/encoders
```

Ожидается 20 строк данных плюс заголовок. [Сохранённый результат](work/results/detector/submission_check/sample.csv) можно сопоставить по `id`. Численные скоры могут немного различаться между средами.

### Новый прогон на public

Положить исходный `public.parquet` из задания в корень репозитория. Первая команда устанавливает зависимости оценщика. Следующие команды извлекают только идентификаторы и тексты, запускают детектор и сверяют новые прогнозы с разметкой.

```bash
python -m pip install pandas==2.2.3 pyarrow==26.0.1
python -c "import pandas as pd; pd.read_parquet('public.parquet', columns=['id','text']).to_json('public_check.jsonl', orient='records', lines=True, force_ascii=False)"
python release/predict.py --input public_check.jsonl --output public_check.csv --weights work/weights/detector.joblib --encoders work/weights/encoders
python evaluate.py --labels public.parquet --predictions public_check.csv --out public_check.json
```

В [сохранённом прогоне](work/results/detector/submission_check/official_public.json) на 4 113 документах PR-AUC составил 0,9765, F1 составил 0,9243. Часть public использована для обучения и выбора модели. Для оценки качества на [823 отложенных документах](work/results/detector/official_test.json) PR-AUC составил 0,9152, F1 составил 0,8300.

Для отдельной проверки оценщика по ранее сохранённым прогнозам достаточно выполнить следующую команду после установки зависимостей.

```bash
python evaluate.py --labels public.parquet --predictions work/results/detector/submission_check/predictions.csv
```

## Материалы

- [Отчёт](work/REPORT.md) и [карточка данных](work/DATA_CARD.md).
- [Корпус RU/EN-пар](work/data/pairs.parquet).
- [Оценки по Common Crawl](work/results/cc_share.csv) и [покрытие по годам и языкам](work/results/wet_crawl_coverage.csv).
- [Открытые источники и предобученные веса](SOURCES.md).
- [Оценка итогового детектора на отложенных группах public](work/results/detector/official_test.json).
- [Замер на 3 000 текстах](work/results/detector/benchmark.json).
- [Файлы самопроверки](work/results/detector/submission_check).
- [Основной ноутбук](CU_LLM_Colab.ipynb) и [отдельный прогон Common Crawl](Common_Crawl.ipynb).
- [Веса детектора](https://disk.yandex.ru/d/6SpI398KqwaQmw) и выборка Common Crawl [cc_2018_2026.parquet](https://disk.yandex.ru/d/gFele-05XJa2rw).

## Воспроизведение исследования

Длительный запуск включает обучение, генерацию текстов и загрузку внешних данных. В папке, указанной в `--inputs`, должны находиться пять файлов задания, а именно `public.parquet`, `baseline_tfidf.py`, `evaluate.py`, `sample_input.jsonl` и `sample_predictions.csv`. Каталог результатов по умолчанию называется `work`. Первый прогон скачивает публичные данные и предобученные веса.

```bash
python -m pip install -r requirements.txt
python run_all.py full --inputs . --work work_fresh
```

Длинные тексты обрабатываются по ограниченным фрагментам. Для детектора признаки строятся по тексту. URL public участвуют в группировке при разбиении. Для исследовательских методов пороги выбираются на валидационной части внешнего корпуса. Для итогового детектора public разбит на группы для обучения, валидации и теста. Официальный бейзлайн переобучается на всём public, поэтому его оценка на этом же файле приведена как проверка запуска.

## Common Crawl

Для проверки тематических оценок скачать [cc_2018_2026.parquet](https://disk.yandex.ru/d/gFele-05XJa2rw) и сохранить файл как `work/data/cc_2018_2026.parquet`. Для разметки своих текстов и пересчёта годовых оценок по готовым прогнозам этот файл не нужен.

В итоговой выборке 8 640 документов за 2018–2026 годы. За каждый год взято по четыре WET-шарда. Ссылки на фактически использованные шарды есть в [журнале](work/results/wet_crawl_downloads.csv). При повторном скачивании недоступный шард может замениться резервным.

После установки зависимостей для разметки и оценки на public годовые и доменные оценки можно пересчитать по [сохранённым предсказаниям](work/results/cc_share.scores.parquet) и файлу `public.parquet` из задания. Команда пишет результат в отдельную папку.

```bash
python cc_share.py --scored work/results/cc_share.scores.parquet --public public.parquet --splits work/results/detector/splits.csv --calibration work/results/detector/detector_public.csv --output work_fresh/results/cc_share.csv
```

[Тематические оценки](work/results/cc_topics.csv) получены в `cc_topics.py`. [Метки тем](work/results/cc_topics.labels.parquet) связываются с предсказаниями по `id`.

Чтобы повторить тематическую разбивку на тех же 8 640 страницах, выполнить из корня репозитория после предыдущей команды.

```bash
python cc_topics.py --crawl work/data/cc_2018_2026.parquet --scores work/results/cc_share.scores.parquet --public public.parquet --splits work/results/detector/splits.csv --calibration work/results/detector/detector_public.csv --output work_fresh/results/cc_topics.csv
```

В ранних логах `CU_LLM/` использовалось как условное имя корня проекта. Имя папки на диске может быть любым.
