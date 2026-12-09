"""Безопасное маскирование (замена сущностей маркерами справа налево с обработкой перекрытий)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

# Приоритет классов при слиянии перекрывающихся диапазонов (выше = критичнее риск утечки)
CLASS_PRIORITY: Dict[str, int] = {
    "ИДЕНТИФИКАТОР": 8,
    "ТЕЛЕФОН": 7,
    "ПОЧТА": 6,
    "ИМЯ": 5,
    "МЕСТО": 4,
    "ОРГАНИЗАЦИЯ": 3,
    "ДАТА": 2,
    "ВОЗРАСТ": 1,
}


def resolve_overlaps(
    text: str,
    spans: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Нормализует и разрешает перекрытия диапазонов с приоритетом безопасности (без утечки хвостов).

    Правило разрешения перекрытий:
    - Сначала отбрасываются некорректные/пустые диапазоны и проверяются границы текста.
    - Пересекающиеся или вложенные диапазоны объединяются в общий покрывающий диапазон
      [min_start, max_end), чтобы ни один символ потенциально идентифицирующего фрагмента
      не остался нескрытым.
    - При конфликте типов у объединённого диапазона выбирается метка с более высоким
      приоритетом риска (или более длинный диапазон при равном приоритете).
    """
    cleaned: List[Dict[str, Any]] = []
    text_len = len(text)
    for sp in spans:
        start = int(sp["start"])
        end = int(sp["end"])
        label = str(sp["label"])
        if start < 0 or end > text_len or start >= end:
            raise ValueError(
                f"Недопустимый диапазон маскирования [{start}, {end}) для текста длины {text_len}"
            )
        cleaned.append({"start": start, "end": end, "label": label})

    if not cleaned:
        return []

    cleaned.sort(key=lambda s: (s["start"], -s["end"]))

    merged: List[Dict[str, Any]] = [dict(cleaned[0])]
    for cur in cleaned[1:]:
        prev = merged[-1]
        if cur["start"] < prev["end"]:
            # Перекрытие: расширяем границу и выбираем приоритетную метку
            prev_len = prev["end"] - prev["start"]
            cur_len = cur["end"] - cur["start"]
            prev_key = (CLASS_PRIORITY.get(prev["label"], 0), prev_len)
            cur_key = (CLASS_PRIORITY.get(cur["label"], 0), cur_len)
            chosen_label = cur["label"] if cur_key > prev_key else prev["label"]
            prev["end"] = max(prev["end"], cur["end"])
            prev["label"] = chosen_label
        else:
            merged.append(dict(cur))

    for sp in merged:
        sp["text"] = text[sp["start"]:sp["end"]]
    return merged


def mask_text(
    text: str,
    spans: Sequence[Dict[str, Any]],
    marker_template: str = "[{label}]",
) -> Tuple[str, List[Dict[str, Any]]]:
    """Заменяет найденные сущности маркерами строго справа налево.

    Замена справа налево гарантирует, что изменение длины строки в конце текста
    не сдвигает символьные позиции сущностей, расположенных левее.
    """
    resolved = resolve_overlaps(text, spans)
    masked = text
    for sp in sorted(resolved, key=lambda s: s["start"], reverse=True):
        marker = marker_template.format(label=sp["label"])
        masked = masked[: sp["start"]] + marker + masked[sp["end"] :]
    return masked, resolved
