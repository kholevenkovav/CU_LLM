# Карточка данных

## Корпус пар

В [pairs.parquet](data/pairs.parquet) 702 текста, объединённых в 351 пару. Тексты из LLMTrace сопоставлены по теме, языку и типу источника. Пары совпадают по признаку Markdown, отношение длин от 0,67 до 1,50. Для разбиения используются тематические группы и близкие дубли по триграммам. Группы с близкими дублями из public исключены. Часть типов источников выделена в OOD. URL здесь ведёт к репозиторию LLMTrace. Исходные адреса отдельных документов в этой выгрузке недоступны.

| source | split | lang | label | n | median_length | markdown_share |
| --- | --- | --- | --- | --- | --- | --- |
| LLMTrace | ood | en | 0 | 73 | 1462.0000 | 0.0000 |
| LLMTrace | ood | en | 1 | 73 | 1319.0000 | 0.0000 |
| LLMTrace | ood | ru | 0 | 2 | 212.0000 | 0.0000 |
| LLMTrace | ood | ru | 1 | 2 | 272.0000 | 0.0000 |
| LLMTrace | test | en | 0 | 26 | 1400.5000 | 0.0000 |
| LLMTrace | test | en | 1 | 26 | 1593.5000 | 0.0000 |
| LLMTrace | test | ru | 0 | 29 | 1536.0000 | 0.0000 |
| LLMTrace | test | ru | 1 | 29 | 1720.0000 | 0.0000 |
| LLMTrace | train | en | 0 | 78 | 1486.0000 | 0.0000 |
| LLMTrace | train | en | 1 | 78 | 1341.0000 | 0.0000 |
| LLMTrace | train | ru | 0 | 88 | 1403.0000 | 0.0227 |
| LLMTrace | train | ru | 1 | 88 | 1559.5000 | 0.0227 |
| LLMTrace | val | en | 0 | 26 | 933.0000 | 0.0000 |
| LLMTrace | val | en | 1 | 26 | 1030.5000 | 0.0000 |
| LLMTrace | val | ru | 0 | 29 | 1850.0000 | 0.0690 |
| LLMTrace | val | ru | 1 | 29 | 1856.0000 | 0.0690 |

## Генераторы LLMTrace

| lang | generator | mode | size |
| --- | --- | --- | --- |
| en | CohereForAI/c4ai-command-r-08-2024 | create | 9 |
| en | CohereForAI/c4ai-command-r-08-2024 | delete | 9 |
| en | CohereForAI/c4ai-command-r-08-2024 | expand | 9 |
| en | CohereForAI/c4ai-command-r-08-2024 | update | 9 |
| en | Qwen/Qwen2.5-72B-Instruct | create | 9 |
| en | Qwen/Qwen2.5-72B-Instruct | delete | 9 |
| en | Qwen/Qwen2.5-72B-Instruct | expand | 9 |
| en | Qwen/Qwen2.5-72B-Instruct | update | 9 |
| en | databricks/dbrx-instruct | create | 9 |
| en | databricks/dbrx-instruct | delete | 9 |
| en | databricks/dbrx-instruct | expand | 9 |
| en | databricks/dbrx-instruct | update | 9 |
| en | gemini-2.0-flash | create | 9 |
| en | gemini-2.0-flash | delete | 4 |
| en | gemini-2.0-flash | expand | 9 |
| en | gemini-2.0-flash | update | 9 |
| en | mistralai/Ministral-8B-Instruct-2410 | create | 9 |
| en | mistralai/Ministral-8B-Instruct-2410 | delete | 1 |
| en | mistralai/Ministral-8B-Instruct-2410 | expand | 9 |
| en | mistralai/Ministral-8B-Instruct-2410 | update | 9 |
| en | unsloth/Llama-3.3-70B-Instruct | create | 9 |
| en | unsloth/Llama-3.3-70B-Instruct | delete | 9 |
| en | unsloth/Llama-3.3-70B-Instruct | expand | 9 |
| en | unsloth/Llama-3.3-70B-Instruct | update | 9 |
| ru | CohereForAI/c4ai-command-r-08-2024 | delete | 9 |
| ru | CohereForAI/c4ai-command-r-08-2024 | expand | 9 |
| ru | CohereForAI/c4ai-command-r-08-2024 | update | 9 |
| ru | Qwen/Qwen2.5-72B-Instruct | delete | 9 |
| ru | Qwen/Qwen2.5-72B-Instruct | expand | 9 |
| ru | Qwen/Qwen2.5-72B-Instruct | update | 9 |
| ru | databricks/dbrx-instruct | delete | 9 |
| ru | databricks/dbrx-instruct | expand | 9 |
| ru | databricks/dbrx-instruct | update | 9 |
| ru | gpt-4o | create | 9 |
| ru | gpt-4o | expand | 9 |
| ru | mistralai/Ministral-8B-Instruct-2410 | delete | 9 |
| ru | mistralai/Ministral-8B-Instruct-2410 | expand | 9 |
| ru | mistralai/Ministral-8B-Instruct-2410 | update | 9 |
| ru | unsloth/Llama-3.3-70B-Instruct | delete | 4 |
| ru | unsloth/Llama-3.3-70B-Instruct | expand | 9 |
| ru | unsloth/Llama-3.3-70B-Instruct | update | 9 |

LLMTrace использует задания create, expand, delete и update. Исходные промпты сохранены в колонке prompt.

## Источники и права

LLMTrace распространяется с Apache 2.0. У исходных текстов могут быть отдельные условия. Ревизии источников указаны в [SOURCES.md](../SOURCES.md). SHA-256 файлов задания фиксировались в журнале подготовки исходных данных в Colab.

## Локальные генерации

В локальной выборке 180 строк и 90 пар. На каждую пару приходится человеческий исходник и один сгенерированный вариант. В таблице ниже посчитаны сгенерированные варианты. Человеческие исходники взяты из WET 2020 и 2021 годов. В метаданных сохранены URL, семейство и ревизия генератора, задание, лицензия и полный промпт.

| lang | generator | mode | size |
| --- | --- | --- | --- |
| en | Qwen/Qwen2.5-0.5B-Instruct | continue | 2 |
| en | Qwen/Qwen2.5-0.5B-Instruct | rewrite | 6 |
| en | Qwen/Qwen2.5-0.5B-Instruct | summary | 3 |
| en | Qwen/Qwen2.5-0.5B-Instruct | title | 3 |
| en | Qwen/Qwen2.5-1.5B-Instruct | continue | 4 |
| en | Qwen/Qwen2.5-1.5B-Instruct | rewrite | 3 |
| en | Qwen/Qwen2.5-1.5B-Instruct | summary | 3 |
| en | Qwen/Qwen2.5-1.5B-Instruct | title | 6 |
| en | microsoft/Phi-4-mini-instruct | continue | 6 |
| en | microsoft/Phi-4-mini-instruct | rewrite | 3 |
| en | microsoft/Phi-4-mini-instruct | summary | 4 |
| en | microsoft/Phi-4-mini-instruct | title | 3 |
| ru | Qwen/Qwen2.5-0.5B-Instruct | continue | 5 |
| ru | Qwen/Qwen2.5-0.5B-Instruct | rewrite | 2 |
| ru | Qwen/Qwen2.5-0.5B-Instruct | summary | 5 |
| ru | Qwen/Qwen2.5-0.5B-Instruct | title | 1 |
| ru | Qwen/Qwen2.5-1.5B-Instruct | continue | 4 |
| ru | Qwen/Qwen2.5-1.5B-Instruct | rewrite | 5 |
| ru | Qwen/Qwen2.5-1.5B-Instruct | summary | 5 |
| ru | Qwen/Qwen2.5-1.5B-Instruct | title | 2 |
| ru | microsoft/Phi-4-mini-instruct | continue | 2 |
| ru | microsoft/Phi-4-mini-instruct | rewrite | 5 |
| ru | microsoft/Phi-4-mini-instruct | summary | 4 |
| ru | microsoft/Phi-4-mini-instruct | title | 4 |

Внешняя проверка на текстах Hacker News и Stack Overflow включает 64 строки. Их источники, авторы и лицензии записывались при сборе в Colab. Метрики по внешним доменам находятся в [extra_domains.csv](results/study/extra_domains.csv). Основной опубликованный корпус содержит 702 строки. Отдельные Parquet локальных экспериментов в репозитории и архиве с итоговыми весами не размещены.

## Выборка Common Crawl для оценки долей

Исходная выборка доступна на Яндекс Диске одним файлом [cc_2018_2026.parquet](https://disk.yandex.ru/d/gFele-05XJa2rw) (36 653 351 байт). Для воспроизведения команд из README файл сохраняется в `work/data/`.

SHA-256 файла `66e6db605f7a9498969f16bd5ba65d6e65a554f618d9054cf14950c759391c99`.

В выборке 8 640 записей из 36 WET-шардов за 2018–2026 годы. Для каждого года выбран один снимок. В [журнале](results/wet_crawl_downloads.csv) 36 успешных загрузок и две неудачные попытки в снимках 2018 и 2024 годов. В итоговую выборку вошли четыре шарда каждого года.

На каждый шард приходится по 80 документов из трёх групп, всего 240. Язык определялся через pycld2 по началу текста. В `other` попали другие языки, неуверенные определения и ошибки распознавания. Равные квоты дают по 320 документов на группу в год. В оценках учитывается вес документа внутри шарда и языковой группы.

Все ID и URL уникальны. В поле `text` 8 549 различных значений. Повторные вхождения одинаковых текстов на разных страницах сохранены. Единица анализа здесь веб-документ. В выборке 8 353 доменных имени.

[Предсказания](results/cc_share.scores.parquet) содержат идентификатор документа, адрес, дату, домен, шард, год, язык, вес, скор и решение детектора. [Метки тем](results/cc_topics.labels.parquet) присоединяются по `id`. Скрипт [cc_topics.py](../cc_topics.py) ищет совпадения со словарями 12 тем в первых 6 000 символах. Выбирается тема с наибольшим числом совпадений, при равенстве берётся первая по порядку словарей. Если совпадений в лучшей теме меньше двух, документ получает `unclassified`. Таких документов 3 998 из 8 640 (46,3%).

В [основной таблице](results/cc_share.csv) поле `domain` содержит доменное имя или `all`. В [тематической таблице](results/cc_topics.csv) то же поле содержит название темы или `all`. Пустые границы интервала означают, что оценить его по заданным критериям не удалось. Права на исходные страницы сохраняются за их правообладателями.
