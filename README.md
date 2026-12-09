# Обезличивание медицинских текстов: распознавание сущностей (Лабораторная работа №4)

Учебный воспроизводимый проект по распознаванию и безопасному маскированию потенциально идентифицирующих фрагментов в русскоязычных медицинских текстах на базе схемы **BIO** и моделей семейства BERT.

> **Источник архитектурной идеи:** исходный исследовательский репозиторий *BERT-based medical text de-identification* (`allenai/scibert_scivocab_uncased` на MIMIC-III; оригинальные файлы `Pre-processing.ipynb`, `De-identification NB.ipynb` и англоязычные словари сохранены в корне для прозрачного сравнения).
> **Безопасность данных:** реальные медицинские записи, реальные персональные данные и закрытый корпус MIMIC-III **не используются**. Все русскоязычные тексты полностью синтетические.

---

## Структура репозитория

```text
.
├── README.md                       # Инструкция запуска и сводка проекта
├── requirements.txt                # Зафиксированные версии библиотек (вкл. PyTorch cu128)
├── configs/
│   ├── data_config.yaml            # Параметры генерации синтетического корпуса (seed=42)
│   ├── scibert.yaml                # Конфигурация E0.2 (allenai/scibert_scivocab_uncased)
│   └── rubert.yaml                 # Конфигурация E1 (DeepPavlov/rubert-base-cased)
├── data/
│   ├── README.md                   # Паспорт данных (поля, разбиение, SHA-256, ограничения)
│   ├── synthetic_corpus.jsonl      # 130 синтетических записей (train/val/test)
│   ├── train.jsonl / val.jsonl / test.jsonl
│   ├── dataset_stats.json          # Автопроверенная статистика корпуса
│   ├── templates_snapshot.json     # Зафиксированный реестр 26 семейств шаблонов
│   └── preview_texts.txt           # Читаемый просмотр всех 130 записей
├── src/
│   ├── schema.py                   # 8 классов, 17 BIO-меток, токенизация со смещениями
│   ├── generate_corpus.py          # Генератор синтетического корпуса и автовалидатор
│   ├── alignment.py                # Согласование BIO с подтокенами (-100, consistent_i)
│   ├── metrics.py                  # Строгие метрики сущностей, FN, матрица ошибок, бутстреп
│   ├── masking.py                  # Разрешение перекрытий и маскирование справа налево
│   ├── rules_baseline.py           # E0.1: регулярные выражения (ПОЧТА, ТЕЛЕФОН, полис)
│   ├── train_ner.py                # Воспроизводимое обучение и оценка SciBERT / RuBERT
│   ├── compare_models.py           # Сводная таблица сравнения всех решений
│   └── error_analysis.py           # Галерея 13 ошибок и примеры маскирования до/после
├── tests/
│   └── test_pipeline.py            # 6 обязательных быстрых автотестов (pytest)
├── reports/
│   ├── lab04-report.md             # Итоговый отчёт по лабораторной работе №4
│   ├── model_and_threat_card.md    # Паспорт модели и паспорт угроз (7 разделов)
│   ├── comparison_table.md         # Общая и поклассовая таблицы метрик
│   ├── error_gallery.md            # Галерея 13 обезличенных синтетических ошибок
│   └── masking_examples.md         # Примеры безопасного маскирования до/после
└── runs/                           # Журналы запусков, метрики, env_info.json (веса в .gitignore)
```

---

## Окружение (фактически проверено)

- **ОС:** Windows (`Windows-10-10.0.19044-SP0`, PowerShell 5.1)
- **Python:** `3.12.10`
- **GPU:** `NVIDIA GeForce RTX 5070` (12 ГБ, `sm_120`, CUDA `12.8`)
- **Ключевые библиотеки:** `torch 2.11.0+cu128`, `transformers 5.26.0`, `tokenizers 0.23.3`, `scikit-learn 1.9.1`, `pytest 9.2.0` (см. [runs/env_info.json](runs/env_info.json) и [requirements.txt](requirements.txt)).

---

## Быстрое воспроизведение (PowerShell 5.1)

```powershell
# 1. Создание виртуального окружения и установка зависимостей
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Генерация синтетического корпуса (130 записей, seed=42) и автопроверка
$env:PYTHONUTF8="1"
.\.venv\Scripts\python.exe -m src.generate_corpus

# 3. Запуск 6 быстрых автотестов (демонстрационный сценарий для защиты)
.\.venv\Scripts\python.exe -m pytest -v

# 4. Запуск экспериментов E0 (правила + SciBERT), E1 (RuBERT), сводки и анализа ошибок
.\.venv\Scripts\python.exe -m src.rules_baseline
.\.venv\Scripts\python.exe -m src.train_ner --config configs/scibert.yaml
.\.venv\Scripts\python.exe -m src.train_ner --config configs/rubert.yaml
.\.venv\Scripts\python.exe -m src.compare_models
.\.venv\Scripts\python.exe -m src.error_analysis
```

---

## Основные результаты на тестовой выборке (`data/test.jsonl`, 145 сущностей)

| Модель | Micro P | Micro R | Micro $F_1$ (95% ДИ) | Macro $F_1$ | Token Acc (доп.) | Пропуски FN | Критич. FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0.1 Правила (8 классов) | 1.0000 | 0.2345 | **0.3799** `[0.3368; 0.4181]` | 0.2841 | 0.7499 | 111 | 35 |
| E0.1 Правила (3 охвач. класса) | 1.0000 | 0.6800 | **0.8095** `[0.7586; 0.8571]` | 0.7576 | 0.7499 | 16 | 16 |
| E0.2 SciBERT (`allenai/scibert_scivocab_uncased`) | 0.9380 | 0.8345 | **0.8832** `[0.8571; 0.9078]` | 0.8591 | 0.9616 | 24 | 1 |
| E1 RuBERT (`DeepPavlov/rubert-base-cased`) | 0.9247 | **0.9310** | **0.9278** `[0.8897; 0.9639]` | **0.9313** | 0.9858 | **10** | 1 |

Полный анализ, поклассовые таблицы, галерея 13 ошибок и паспорта находятся в:
- [reports/lab04-report.md](reports/lab04-report.md)
- [reports/model_and_threat_card.md](reports/model_and_threat_card.md)
- [reports/error_gallery.md](reports/error_gallery.md)
- [reports/masking_examples.md](reports/masking_examples.md)
- [data/README.md](data/README.md)
