"""Согласование BIO-меток с подтокенами (word_ids) и декодирование в символьные позиции."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from src.schema import bio_to_char_spans

IGNORE_INDEX: int = -100


def align_labels(
    word_labels: Sequence[str],
    word_ids: Sequence[Optional[int]],
    label2id: Dict[str, int],
    subtoken_strategy: str = "consistent_i",
) -> List[int]:
    """Согласует словесные BIO-метки с последовательностью подтокенов токенизатора.

    Правила (раздел 5.1 лабораторной работы):
    1. Специальные токены ([CLS], [SEP]) и дополнение (PAD), для которых word_id is None,
       получают метку -100 (игнорируется функцией потерь).
    2. Первому подтокену слова назначается исходная B-, I- или O-метка.
    3. Последующим подтокенам того же слова при стратегии "consistent_i" (единая стратегия
       для обучения и оценивания) назначается согласованная I-метка (B-X -> I-X, I-X -> I-X,
       O -> O); альтернативно при стратегии "ignore" назначается -100.
    """
    if subtoken_strategy not in ("consistent_i", "ignore"):
        raise ValueError(f"Неподдерживаемая стратегия подтокенов: {subtoken_strategy!r}")

    result: List[int] = []
    previous_word_id: Optional[int] = None

    for word_id in word_ids:
        if word_id is None:
            result.append(IGNORE_INDEX)
        elif word_id != previous_word_id:
            label = word_labels[word_id]
            result.append(label2id[label])
        else:
            if subtoken_strategy == "ignore":
                result.append(IGNORE_INDEX)
            else:
                label = word_labels[word_id]
                if label.startswith("B-"):
                    label = "I-" + label[2:]
                result.append(label2id[label])
        previous_word_id = word_id

    return result


def decode_subtoken_predictions(
    pred_label_ids: Sequence[int],
    word_ids: Sequence[Optional[int]],
    id2label: Dict[int, str],
    num_words: int,
) -> List[str]:
    """Преобразует предсказания по подтокенам обратно в BIO-метки на уровне слов.

    Для каждого слова берётся предсказание его первого подтокена (согласовано с align_labels).
    Если текст был обрезан по max_length и последние слова не попали в окно, им ставится 'O'.
    """
    if len(pred_label_ids) != len(word_ids):
        raise ValueError(
            f"Длина предсказаний ({len(pred_label_ids)}) не совпадает с длиной word_ids ({len(word_ids)})"
        )

    word_bio: List[str] = ["O"] * num_words
    previous_word_id: Optional[int] = None

    for pred_id, word_id in zip(pred_label_ids, word_ids):
        if word_id is None:
            previous_word_id = None
            continue
        if word_id != previous_word_id and 0 <= word_id < num_words:
            word_bio[word_id] = id2label[int(pred_id)]
        previous_word_id = word_id

    return word_bio


def decode_to_char_spans(
    text: str,
    token_offsets: Sequence[Tuple[int, int]],
    pred_label_ids: Sequence[int],
    word_ids: Sequence[Optional[int]],
    id2label: Dict[int, str],
) -> Tuple[List[str], List[Dict[str, object]]]:
    """Восстанавливает словесные BIO-метки и символьные диапазоны сущностей в исходном тексте."""
    word_bio = decode_subtoken_predictions(
        pred_label_ids=pred_label_ids,
        word_ids=word_ids,
        id2label=id2label,
        num_words=len(token_offsets),
    )
    spans = bio_to_char_spans(text=text, offsets=token_offsets, bio_tags=word_bio)
    return word_bio, spans
