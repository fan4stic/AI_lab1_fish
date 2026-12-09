"""Схема сущностей и BIO-разметки для задачи обезличивания медицинских текстов."""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

ENTITY_CLASSES: Tuple[str, ...] = (
    "ИМЯ",
    "ДАТА",
    "ТЕЛЕФОН",
    "ПОЧТА",
    "ИДЕНТИФИКАТОР",
    "МЕСТО",
    "ОРГАНИЗАЦИЯ",
    "ВОЗРАСТ",
)

ENTITY_RISK_INFO: Dict[str, Dict[str, str]] = {
    "ИМЯ": {
        "risk_category": "имя",
        "severity": "высокий",
        "example": "Иванов Иван / Ящерко Я.И.",
    },
    "ДАТА": {
        "risk_category": "дата",
        "severity": "средний",
        "example": "14.12.2026 / 19 ноября 2026 г.",
    },
    "ТЕЛЕФОН": {
        "risk_category": "контакт",
        "severity": "высокий",
        "example": "+7 900 000-00-00 / +79000000101",
    },
    "ПОЧТА": {
        "risk_category": "контакт",
        "severity": "высокий",
        "example": "test@example.org",
    },
    "ИДЕНТИФИКАТОР": {
        "risk_category": "идентификатор",
        "severity": "критический",
        "example": "полис 0000 000000 / СНИЛС 000-000-010 01",
    },
    "МЕСТО": {
        "risk_category": "место",
        "severity": "средний",
        "example": "г. Петрозаводск / ул.Ленина 10",
    },
    "ОРГАНИЗАЦИЯ": {
        "risk_category": "организация",
        "severity": "средний",
        "example": "ГБУЗ «Учебная больница №1» / ГБ №4",
    },
    "ВОЗРАСТ": {
        "risk_category": "косвенный идентификатор",
        "severity": "средний",
        "example": "87 лет / 25",
    },
}

CRITICAL_ENTITY_CLASSES: Tuple[str, ...] = (
    "ИДЕНТИФИКАТОР",
    "ТЕЛЕФОН",
    "ПОЧТА",
    "ИМЯ",
)

# Схема BIO: O (вне сущности), B-<КЛАСС> (начало), I-<КЛАСС> (внутренняя часть).
BIO_LABELS: Tuple[str, ...] = ("O",) + tuple(
    f"{prefix}-{entity}"
    for entity in ENTITY_CLASSES
    for prefix in ("B", "I")
)

LABEL2ID: Dict[str, int] = {label: idx for idx, label in enumerate(BIO_LABELS)}
ID2LABEL: Dict[int, str] = {idx: label for idx, label in enumerate(BIO_LABELS)}

# Разбиение текста на словесные токены и одиночные знаки пунктуации
# (согласовано с предобработкой WordPiece в BERT, чтобы пунктуация не «прилипала» к сущностям).
TOKEN_PATTERN = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+|[^\sA-Za-zА-Яа-яЁё0-9]")


def tokenize_with_offsets(text: str) -> Tuple[List[str], List[Tuple[int, int]]]:
    """Разбивает текст на токены и возвращает их символьные границы [start, end)."""
    tokens: List[str] = []
    offsets: List[Tuple[int, int]] = []
    for match in TOKEN_PATTERN.finditer(text):
        tokens.append(match.group(0))
        offsets.append((match.start(), match.end()))
    return tokens, offsets


def validate_entities(text: str, entities: Sequence[Dict[str, object]]) -> None:
    """Проверяет допустимость символьных диапазонов, классов и отсутствие пересечений."""
    sorted_ents = sorted(entities, key=lambda e: (int(e["start"]), int(e["end"])))
    prev_end = -1
    for ent in sorted_ents:
        start = int(ent["start"])
        end = int(ent["end"])
        label = str(ent["label"])
        expected_text = ent.get("text")

        if label not in ENTITY_CLASSES:
            raise ValueError(f"Неизвестный класс сущности: {label!r}")
        if start < 0 or end > len(text) or start >= end:
            raise ValueError(
                f"Недопустимые границы сущности [{start}, {end}) при длине текста {len(text)}"
            )
        if start < prev_end:
            raise ValueError(
                f"Запрещённое пересечение диапазонов: сущность [{start}, {end}) "
                f"пересекается с предыдущей (end={prev_end})"
            )
        actual_substr = text[start:end]
        if expected_text is not None and actual_substr != expected_text:
            raise ValueError(
                f"Подстрока по позициям [{start}, {end})={actual_substr!r} "
                f"не совпадает с сохранённой {expected_text!r}"
            )
        prev_end = end


def char_spans_to_bio(
    text: str,
    entities: Sequence[Dict[str, object]],
) -> Tuple[List[str], List[Tuple[int, int]], List[str]]:
    """Преобразует текст и символьные диапазоны сущностей в токены, смещения и BIO-метки."""
    validate_entities(text, entities)
    tokens, offsets = tokenize_with_offsets(text)
    bio_tags: List[str] = ["O"] * len(tokens)

    for ent in sorted(entities, key=lambda e: (int(e["start"]), int(e["end"]))):
        ent_start = int(ent["start"])
        ent_end = int(ent["end"])
        ent_label = str(ent["label"])

        matched_indices: List[int] = []
        for idx, (tok_start, tok_end) in enumerate(offsets):
            if tok_end <= ent_start:
                continue
            if tok_start >= ent_end:
                break
            matched_indices.append(idx)

        if not matched_indices:
            raise ValueError(
                f"Сущность [{ent_start}, {ent_end}) ({ent_label}) не покрыла ни одного токена."
            )

        first_tok_start = offsets[matched_indices[0]][0]
        last_tok_end = offsets[matched_indices[-1]][1]
        if first_tok_start != ent_start or last_tok_end != ent_end:
            raise ValueError(
                f"Границы сущности [{ent_start}, {ent_end})={text[ent_start:ent_end]!r} "
                f"не совпадают с границами токенов [{first_tok_start}, {last_tok_end})="
                f"{text[first_tok_start:last_tok_end]!r}."
            )

        for pos, tok_idx in enumerate(matched_indices):
            if bio_tags[tok_idx] != "O":
                raise ValueError(f"Токен #{tok_idx} уже размечен меткой {bio_tags[tok_idx]}")
            prefix = "B" if pos == 0 else "I"
            bio_tags[tok_idx] = f"{prefix}-{ent_label}"

    return tokens, offsets, bio_tags


def bio_to_char_spans(
    text: str,
    offsets: Sequence[Tuple[int, int]],
    bio_tags: Sequence[str],
) -> List[Dict[str, object]]:
    """Восстанавливает сущности с символьными позициями [start, end) из BIO-меток."""
    if len(offsets) != len(bio_tags):
        raise ValueError(
            f"Длина offsets ({len(offsets)}) не совпадает с длиной bio_tags ({len(bio_tags)})"
        )

    spans: List[Dict[str, object]] = []
    cur_label: str | None = None
    cur_start: int | None = None
    cur_end: int | None = None

    def flush() -> None:
        nonlocal cur_label, cur_start, cur_end
        if cur_label is not None and cur_start is not None and cur_end is not None:
            spans.append(
                {
                    "start": cur_start,
                    "end": cur_end,
                    "label": cur_label,
                    "text": text[cur_start:cur_end],
                }
            )
        cur_label = None
        cur_start = None
        cur_end = None

    for (tok_start, tok_end), tag in zip(offsets, bio_tags):
        if tag == "O":
            flush()
        elif tag.startswith("B-"):
            flush()
            cur_label = tag[2:]
            cur_start = tok_start
            cur_end = tok_end
        elif tag.startswith("I-"):
            ent_label = tag[2:]
            if cur_label == ent_label:
                cur_end = tok_end
            else:
                # Безопасное восстановление при осиротевшем I-теге: открываем новую сущность.
                flush()
                cur_label = ent_label
                cur_start = tok_start
                cur_end = tok_end
        else:
            raise ValueError(f"Некорректная BIO-метка: {tag!r}")

    flush()
    return spans
