# Источники данных и весов

| Источник | Где используется |
|---|---|
| [LLMTrace, исходный test.jsonl](https://huggingface.co/datasets/iitolstykh/LLMTrace_classification/resolve/252e21e3dca713bc82bc3c1ef73bf533d7c9fc7e/test.jsonl) | Тематически парный корпус RU/EN. Название файла относится к разбиению LLMTrace. В работе применяется собственное групповое разбиение. |
| [Common Crawl](https://data.commoncrawl.org/) | WET для локальных пар и годовых оценок. Список снимков в `collect_cc.py`. URL, время снимка и путь каждого шарда доступны в данных. |
| [RU Hard, зафиксированная версия](https://github.com/CoffeBank/Ru-hard-detection-dataset/tree/2d6477427de88ec8ad86698917fe16f49a556b81) | Дополнительные русскоязычные срезы. |
| [Hacker News Search](https://hn.algolia.com/api) и [Stack Exchange API](https://api.stackexchange.com/docs) | Эксперименты с форумом и вопросами с кодом. В API задано ограничение по дате. Ссылки на взятые записи сохраняются. Выдача API со временем может измениться. |

| Веса | Роль |
|---|---|
| [Multilingual E5 Small](https://huggingface.co/Xenova/multilingual-e5-small/tree/761b726dd34fb83930e26aab4e9ac3899aa1fa78) | Эмбеддинги |
| [FLAN-T5 Small](https://huggingface.co/Xenova/flan-t5-small/tree/ec15bc2d425022b2de62f639b15cfea4bd9b8b3b) | Zero-shot судья |
| [Qwen2.5 0.5B](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/tree/41ba88dbac95fed2528c92514c131d73eb5a174b), [Qwen2.5 1.5B](https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/tree/9eadc66189c7641e1ddd226b8267a9119b2ce2d4), [Phi-4 Mini](https://huggingface.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF/tree/7ff82c2aaa4dde30121698a973765f39be5288c0) | Локальная генерация. Варианты Q4_K_M закреплены в `llm_cpu.py`. |
| [Ettin](https://huggingface.co/Deckard618/textdet/tree/8b677e1bd3bc6421ae710352cda13ca65502147b), [Russian ModernBERT Detector](https://huggingface.co/toiletsandpaper/russian-ai-text-detector-modernbert/tree/00141fe7ab18291ef0c4ab75bc00c0797e590a8b), [Multilingual AI Text Detector](https://huggingface.co/mujian2026/multilingual-ai-text-detector/tree/60be618d23e169de6fe04b8e6135be7d8976abb7) | Открытые компоненты ансамбля. История их обучения известна по карточкам авторов. Отсутствие пересечений с закрытой выборкой не проверено. |
