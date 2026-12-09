"""Минимальные автоматические проверки цепочки обезличивания (раздел 9 лабораторной №4)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.alignment import IGNORE_INDEX, align_labels, decode_to_char_spans
from src.masking import mask_text, resolve_overlaps
from src.metrics import (
    bootstrap_entity_ci,
    compute_confusion_and_boundary_errors,
    compute_entity_metrics,
    compute_token_accuracy,
)
from src.schema import (
    ID2LABEL,
    LABEL2ID,
    bio_to_char_spans,
    char_spans_to_bio,
    validate_entities,
)


# ---------------------------------------------------------------------------
# 1. Символьные позиции точно восстанавливают исходную подстроку
# ---------------------------------------------------------------------------


def test_char_positions_restore_exact_substring() -> None:
    text = (
        "Выписной эпикриз от 14.12.2026. Пациент: Ящерко Я.И., возраст 25, "
        "документ: СНИЛС 000-000-010 01, связь: +79000000101, yash@example.org."
    )
    entities = [
        {"start": 20, "end": 30, "label": "ДАТА", "text": "14.12.2026"},
        {"start": 41, "end": 52, "label": "ИМЯ", "text": "Ящерко Я.И."},
        {"start": 62, "end": 64, "label": "ВОЗРАСТ", "text": "25"},
        {"start": 76, "end": 96, "label": "ИДЕНТИФИКАТОР", "text": "СНИЛС 000-000-010 01"},
        {"start": 105, "end": 117, "label": "ТЕЛЕФОН", "text": "+79000000101"},
        {"start": 119, "end": 135, "label": "ПОЧТА", "text": "yash@example.org"},
    ]

    for ent in entities:
        assert text[ent["start"] : ent["end"]] == ent["text"]

    tokens, offsets, bio_tags = char_spans_to_bio(text, entities)
    restored = bio_to_char_spans(text, offsets, bio_tags)
    assert restored == entities
    assert len(tokens) == len(offsets) == len(bio_tags)


def test_corpus_char_positions_and_splits_integrity() -> None:
    corpus_path = Path("data/synthetic_corpus.jsonl")
    assert corpus_path.exists(), "Синтетический корпус не найден"

    records = [json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) >= 120

    groups_by_split = {"train": set(), "val": set(), "test": set()}
    for rec in records:
        text = rec["text"]
        validate_entities(text, rec["entities"])
        for ent in rec["entities"]:
            assert text[ent["start"] : ent["end"]] == ent["text"]
        reconstructed = bio_to_char_spans(text, rec["token_offsets"], rec["bio_tags"])
        assert reconstructed == sorted(rec["entities"], key=lambda e: (e["start"], e["end"]))
        groups_by_split[rec["split"]].add(rec["group_id"])

    assert not (groups_by_split["train"] & groups_by_split["val"])
    assert not (groups_by_split["train"] & groups_by_split["test"])
    assert not (groups_by_split["val"] & groups_by_split["test"])


# ---------------------------------------------------------------------------
# 2. Диапазоны сущностей не выходят за границы и не пересекаются без явного правила
# ---------------------------------------------------------------------------


def test_entity_spans_reject_out_of_bounds_and_overlaps() -> None:
    text = "Пациент Иванов И.И., полис 0000 000102."

    # Выход за границы строки
    with pytest.raises(ValueError):
        validate_entities(text, [{"start": 0, "end": len(text) + 5, "label": "ИМЯ"}])

    # Отрицательная позиция
    with pytest.raises(ValueError):
        validate_entities(text, [{"start": -1, "end": 5, "label": "ИМЯ"}])

    # Запрещённое пересечение диапазонов
    with pytest.raises(ValueError):
        validate_entities(
            text,
            [
                {"start": 8, "end": 19, "label": "ИМЯ"},
                {"start": 14, "end": 25, "label": "ИДЕНТИФИКАТОР"},
            ],
        )


# ---------------------------------------------------------------------------
# 3 & 4. Число меток совпадает с числом входных токенов; спецтокены и PAD == -100
# ---------------------------------------------------------------------------


def test_align_labels_length_special_tokens_and_subtoken_roundtrip() -> None:
    text = "Пациент: Ящерко Я.И., 25."
    entities = [
        {"start": 9, "end": 20, "label": "ИМЯ", "text": "Ящерко Я.И."},
        {"start": 22, "end": 24, "label": "ВОЗРАСТ", "text": "25"},
    ]
    tokens, offsets, word_bio = char_spans_to_bio(text, entities)
    # tokens = ["Пациент", ":", "Ящерко", "Я", ".", "И", ".", ",", "25", "."]
    assert tokens[2] == "Ящерко"

    # Имитируем разбиение WordPiece: "Ящерко" (word_id=2) -> 3 подтокена ("Ящ", "##ер", "##ко"),
    # плюс [CLS] в начале, [SEP] в конце и два [PAD] токена.
    word_ids = [None, 0, 1, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9, None, None, None]
    aligned = align_labels(word_bio, word_ids, LABEL2ID, subtoken_strategy="consistent_i")

    # 3. Число меток строго совпадает с числом входных токенов
    assert len(aligned) == len(word_ids)

    # 4. Метки специальных токенов ([CLS], [SEP]) и дополнения ([PAD]) равны -100
    assert aligned[0] == IGNORE_INDEX
    assert aligned[-3:] == [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]

    # Первый подтокен "Ящерко" получает B-ИМЯ, последующие два — согласованную I-ИМЯ
    assert ID2LABEL[aligned[3]] == "B-ИМЯ"
    assert ID2LABEL[aligned[4]] == "I-ИМЯ"
    assert ID2LABEL[aligned[5]] == "I-ИМЯ"

    # Проверка обратного декодирования в символьные позиции исходного текста
    # (для спецтокенов передаём любую метку 0 — декодер обязан их игнорировать)
    fake_preds = [0 if lbl == IGNORE_INDEX else lbl for lbl in aligned]
    decoded_bio, decoded_spans = decode_to_char_spans(text, offsets, fake_preds, word_ids, ID2LABEL)
    assert decoded_bio == word_bio
    assert decoded_spans == entities


# ---------------------------------------------------------------------------
# 5. Вычислитель метрик правильно считает вручную заданный пример TP, FP и FN
# ---------------------------------------------------------------------------


def test_metrics_manual_tp_fp_fn_and_bootstrap() -> None:
    # Документ 1:
    # - ИМЯ [0, 10): точное совпадение -> TP (ИМЯ)
    # - ТЕЛЕФОН [15, 27): пропущен -> FN (ТЕЛЕФОН)
    # - ДАТА [30, 40): предсказана с обрезанной границей [30, 38) -> 1 FN (ДАТА) + 1 FP (ДАТА)
    # - Лишняя сущность ПОЧТА [50, 65) -> FP (ПОЧТА)
    # Документ 2:
    # - ИДЕНТИФИКАТОР [0, 20): точное совпадение -> TP (ИДЕНТИФИКАТОР)
    # - МЕСТО [25, 40): предсказано как ОРГАНИЗАЦИЯ [25, 40) -> FN (МЕСТО) + FP (ОРГАНИЗАЦИЯ)
    gold_docs = [
        [
            {"start": 0, "end": 10, "label": "ИМЯ"},
            {"start": 15, "end": 27, "label": "ТЕЛЕФОН"},
            {"start": 30, "end": 40, "label": "ДАТА"},
        ],
        [
            {"start": 0, "end": 20, "label": "ИДЕНТИФИКАТОР"},
            {"start": 25, "end": 40, "label": "МЕСТО"},
        ],
    ]
    pred_docs = [
        [
            {"start": 0, "end": 10, "label": "ИМЯ"},
            {"start": 30, "end": 38, "label": "ДАТА"},
            {"start": 50, "end": 65, "label": "ПОЧТА"},
        ],
        [
            {"start": 0, "end": 20, "label": "ИДЕНТИФИКАТОР"},
            {"start": 25, "end": 40, "label": "ОРГАНИЗАЦИЯ"},
        ],
    ]

    metrics = compute_entity_metrics(gold_docs, pred_docs)
    # Всего: TP = 2, FP = 3, FN = 3
    assert metrics["micro"]["tp"] == 2
    assert metrics["micro"]["fp"] == 3
    assert metrics["micro"]["fn"] == 3
    assert metrics["micro"]["precision"] == round(2 / 5, 4)
    assert metrics["micro"]["recall"] == round(2 / 5, 4)
    assert metrics["micro"]["f1"] == round(2 / 5, 4)

    assert metrics["missed_by_class"]["ТЕЛЕФОН"] == 1
    assert metrics["missed_by_class"]["ДАТА"] == 1
    assert metrics["missed_by_class"]["МЕСТО"] == 1
    assert metrics["missed_by_class"]["ИМЯ"] == 0
    assert metrics["critical_fn"] == 1  # пропущен 1 критичный класс (ТЕЛЕФОН)

    # Проверка матрицы путаницы и ошибок границ
    err = compute_confusion_and_boundary_errors(gold_docs, pred_docs)
    assert err["boundary_errors"]["same_type_narrow"] == 1
    assert err["type_mismatch_exact_span"] == 1
    assert err["pure_misses"] == 1
    assert err["pure_spurious"] == 1
    assert err["confusion_matrix"]["МЕСТО"]["ОРГАНИЗАЦИЯ"] == 1

    # Проверка token accuracy (с игнорированием -100)
    tok_acc = compute_token_accuracy([[-100, 0, 1, 2, -100]], [[5, 0, 1, 0, 9]])
    assert tok_acc == round(2 / 3, 4)

    # Проверка бутстрепа
    ci = bootstrap_entity_ci(gold_docs, pred_docs, n_resamples=200, seed=42)
    assert 0.0 <= ci["micro_f1"]["ci_low"] <= ci["micro_f1"]["ci_high"] <= 1.0


# ---------------------------------------------------------------------------
# 6. Маскирование не оставляет исходный синтетический идентификатор и сохраняет остальной текст
# ---------------------------------------------------------------------------


def test_masking_removes_identifiers_handles_overlaps_and_preserves_rest() -> None:
    text = (
        "Пациент: Ящерко Я.И., документ: СНИЛС 000-000-010 01. "
        "При осмотре АД 130/80 мм рт. ст., пульс 74. Связь: +79000000101."
    )
    # Намеренно добавляем перекрывающийся диапазон внутри СНИЛС (например, от конфликта правил и модели)
    spans = [
        {"start": 9, "end": 20, "label": "ИМЯ"},
        {"start": 32, "end": 52, "label": "ИДЕНТИФИКАТОР"},
        {"start": 38, "end": 49, "label": "ДАТА"},  # ложное перекрытие внутри СНИЛС
        {"start": 105, "end": 117, "label": "ТЕЛЕФОН"},
    ]

    resolved = resolve_overlaps(text, spans)
    assert len(resolved) == 3
    assert resolved[1]["label"] == "ИДЕНТИФИКАТОР"  # более высокий приоритет риска сохранён

    masked, _ = mask_text(text, spans)
    assert "Ящерко" not in masked
    assert "000-000-010 01" not in masked
    assert "+79000000101" not in masked
    assert masked == (
        "Пациент: [ИМЯ], документ: [ИДЕНТИФИКАТОР]. "
        "При осмотре АД 130/80 мм рт. ст., пульс 74. Связь: [ТЕЛЕФОН]."
    )
