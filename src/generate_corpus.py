"""Детерминированный генератор синтетического русскоязычного корпуса для NER-обезличивания.

Все персональные сведения в корпусе полностью вымышленные (фиктивные телефоны
серии 900 000-XX-XX, зарезервированные домены @example.org / @example.test / @example.com,
учебные номера полисов/СНИЛС/карт, вымышленные клинические формулировки).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import yaml

from src.schema import (
    BIO_LABELS,
    ENTITY_CLASSES,
    bio_to_char_spans,
    char_spans_to_bio,
    validate_entities,
)

# ---------------------------------------------------------------------------
# Словари синтетических данных (разделены по пулам фамилий, чтобы в test
# встречались ранее не виденные фамилии и проверялось реальное обобщение)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PersonSpec:
    surname_nom: str
    surname_gen: str
    surname_dat: str
    first_nom: str
    first_gen: str
    first_dat: str
    patronymic_nom: str
    patronymic_gen: str
    patronymic_dat: str
    gender: str  # "m" | "f"
    email_slug: str


TRAIN_PEOPLE: List[PersonSpec] = [
    PersonSpec("Иванов", "Иванова", "Иванову", "Алексей", "Алексея", "Алексею", "Сергеевич", "Сергеевича", "Сергеевичу", "m", "ivanov.as"),
    PersonSpec("Смирнова", "Смирновой", "Смирновой", "Елена", "Елены", "Елене", "Викторовна", "Викторовны", "Викторовне", "f", "smirnova.ev"),
    PersonSpec("Кузнецов", "Кузнецова", "Кузнецову", "Дмитрий", "Дмитрия", "Дмитрию", "Олегович", "Олеговича", "Олеговичу", "m", "kuznetsov.do"),
    PersonSpec("Новикова", "Новиковой", "Новиковой", "Ольга", "Ольги", "Ольге", "Николаевна", "Николаевны", "Николаевне", "f", "novikova.on"),
    PersonSpec("Лебедев", "Лебедева", "Лебедеву", "Андрей", "Андрея", "Андрею", "Павлович", "Павловича", "Павловичу", "m", "lebedev.ap"),
    PersonSpec("Козлова", "Козловой", "Козловой", "Татьяна", "Татьяны", "Татьяне", "Игоревна", "Игоревны", "Игоревне", "f", "kozlova.ti"),
    PersonSpec("Зайцев", "Зайцева", "Зайцеву", "Михаил", "Михаила", "Михаилу", "Петрович", "Петровича", "Петровичу", "m", "zaytsev.mp"),
    PersonSpec("Павлова", "Павловой", "Павловой", "Наталья", "Натальи", "Наталье", "Андреевна", "Андреевны", "Андреевне", "f", "pavlova.na"),
    PersonSpec("Соколова", "Соколовой", "Соколовой", "Мария", "Марии", "Марии", "Александровна", "Александровны", "Александровне", "f", "sokolova.ma"),
    PersonSpec("Фёдоров", "Фёдорова", "Фёдорову", "Николай", "Николая", "Николаю", "Иванович", "Ивановича", "Ивановичу", "m", "fedorov.ni"),
    PersonSpec("Петрова-Волкова", "Петровой-Волковой", "Петровой-Волковой", "Анна", "Анны", "Анне", "Владимировна", "Владимировны", "Владимировне", "f", "p.volkova"),
    PersonSpec("Крылов-Орлов", "Крылова-Орлова", "Крылову-Орлову", "Сергей", "Сергея", "Сергею", "Юрьевич", "Юрьевича", "Юрьевичу", "m", "krylov.orlov"),
    PersonSpec("Мельников", "Мельникова", "Мельникову", "Виктор", "Виктора", "Виктору", "Степанович", "Степановича", "Степановичу", "m", "melnikov.vs"),
    PersonSpec("Полякова", "Поляковой", "Поляковой", "Светлана", "Светланы", "Светлане", "Дмитриевна", "Дмитриевны", "Дмитриевне", "f", "polyakova.sd"),
    PersonSpec("Захаров", "Захарова", "Захарову", "Роман", "Романа", "Роману", "Евгеньевич", "Евгеньевича", "Евгеньевичу", "m", "zakharov.re"),
    PersonSpec("Романова", "Романовой", "Романовой", "Ирина", "Ирины", "Ирине", "Валерьевна", "Валерьевны", "Валерьевне", "f", "romanova.iv"),
    PersonSpec("Белозёрова", "Белозёровой", "Белозёровой", "Дарья", "Дарьи", "Дарье", "Максимовна", "Максимовны", "Максимовне", "f", "belozerova.dm"),
    PersonSpec("Тихомиров", "Тихомирова", "Тихомирову", "Владимир", "Владимира", "Владимиру", "Антонович", "Антоновича", "Антоновичу", "m", "tikhomirov.va"),
]

VAL_PEOPLE: List[PersonSpec] = [
    PersonSpec("Морозов", "Морозова", "Морозову", "Константин", "Константина", "Константину", "Денисович", "Денисовича", "Денисовичу", "m", "morozov.kd"),
    PersonSpec("Громова", "Громовой", "Громовой", "Инна", "Инны", "Инне", "Сергеевна", "Сергеевны", "Сергеевне", "f", "gromova.is"),
    PersonSpec("Березняк", "Березняка", "Березняку", "Олег", "Олега", "Олегу", "Васильевич", "Васильевича", "Васильевичу", "m", "bereznyak.ov"),
    PersonSpec("Шестакова-Ли", "Шестаковой-Ли", "Шестаковой-Ли", "Вера", "Веры", "Вере", "Михайловна", "Михайловны", "Михайловне", "f", "shestakova.li"),
    PersonSpec("Ковалёв", "Ковалёва", "Ковалёву", "Артём", "Артёма", "Артёму", "Геннадьевич", "Геннадьевича", "Геннадьевичу", "m", "kovalev.ag"),
    PersonSpec("Журавлёва", "Журавлёвой", "Журавлёвой", "Марина", "Марины", "Марине", "Борисовна", "Борисовны", "Борисовне", "f", "zhuravleva.mb"),
]

TEST_PEOPLE: List[PersonSpec] = [
    PersonSpec("Ящерко", "Ящерко", "Ящерко", "Ярослав", "Ярослава", "Ярославу", "Игоревич", "Игоревича", "Игоревичу", "m", "yash"),
    PersonSpec("Хмелевский", "Хмелевского", "Хмелевскому", "Станислав", "Станислава", "Станиславу", "Романович", "Романовича", "Романовичу", "m", "khmelevskiy.sr"),
    PersonSpec("Дрозд-Соколовская", "Дрозд-Соколовской", "Дрозд-Соколовской", "Юлия", "Юлии", "Юлии", "Аркадьевна", "Аркадьевны", "Аркадьевне", "f", "drozd.s"),
    PersonSpec("Терентьев", "Терентьева", "Терентьеву", "Григорий", "Григория", "Григорию", "Фёдорович", "Фёдоровича", "Фёдоровичу", "m", "terentev.gf"),
    PersonSpec("Калинина", "Калининой", "Калининой", "Ксения", "Ксении", "Ксении", "Витальевна", "Витальевны", "Витальевне", "f", "kalinina.kv"),
    PersonSpec("Щербаков", "Щербакова", "Щербакову", "Павел", "Павла", "Павлу", "Тимурович", "Тимуровича", "Тимуровичу", "m", "shcherbakov.pt"),
]

TRAIN_LOCATIONS_NOM: List[str] = [
    "г. Петрозаводск, пр-т Учебный, д. 7",
    "г. Кондопога",
    "г. Сегежа, ул. Учебная, д. 12",
    "г. Санкт-Петербург, пр-т Примерный, д. 22",
    "пгт. Учебный, пер. Тихий, д. 3",
    "г. Костомукша, ул. Лесная, 8",
    "д. Учебная, ул. Речная, д. 5",
]

TRAIN_LOCATIONS_PREP: List[str] = [
    "г. Петрозаводске",
    "г. Кондопоге",
    "г. Сегеже",
    "г. Санкт-Петербурге",
    "г. Костомукше",
    "пгт. Учебном",
]

VAL_LOCATIONS_NOM: List[str] = [
    "ул.Северная, д. 15, кв. 4",
    "г. Медвежьегорск",
    "г. Пудож, ул. Школьная, д. 19, кв. 11",
    "г. Суоярви, пер. Сосновый, 6",
]

VAL_LOCATIONS_PREP: List[str] = [
    "г. Медвежьегорске",
    "г. Пудоже",
    "г. Суоярви",
]

TEST_LOCATIONS_NOM: List[str] = [
    "ул.Ленина 10",
    "г. Сортавала",
    "г. Олонец, наб. Озёрная, д. 4",
    "г. Кемь, ул. Портовая, д. 18, кв. 2",
    "пос. Шуя, ул. Дачная, 9",
    "г. Беломорск",
]

TEST_LOCATIONS_PREP: List[str] = [
    "г. Сортавале",
    "г. Олонце",
    "г. Кеми",
    "г. Беломорске",
]

TRAIN_ORGANIZATIONS_NOM: List[str] = [
    "ГБУЗ «Учебная поликлиника №2»",
    "ООО «Учебный медцентр»",
    "ГБУЗ «Учебная больница №1»",
    "ФГБУ «Учебный клинический центр»",
    "ЧУЗ «Учебная клиника»",
]

TRAIN_ORGANIZATIONS_PREP: List[str] = [
    "ГБУЗ «Учебной поликлинике №2»",
    "ООО «Учебный медцентр»",
    "ГБУЗ «Учебной больнице №1»",
    "ФГБУ «Учебном клиническом центре»",
    "ЧУЗ «Учебная клиника»",
]

VAL_ORGANIZATIONS_NOM: List[str] = [
    "ГБУЗ РК «Учебный стационар №3»",
    "ГБУЗ «Учебный кардиодиспансер»",
    "АНО «Учебный диагностический центр»",
]

VAL_ORGANIZATIONS_PREP: List[str] = [
    "ГБУЗ РК «Учебном стационаре №3»",
    "ГБУЗ «Учебном кардиодиспансере»",
    "АНО «Учебный диагностический центр»",
]

TEST_ORGANIZATIONS_NOM: List[str] = [
    "ГБ №4",
    "Медсанчасть №12",
    "Клиника восстановительной медицины №7",
    "Поликлиническое отделение №9",
    "ГАУЗ «Северный учебный диспансер»",
]

TEST_ORGANIZATIONS_PREP: List[str] = [
    "ГБ №4",
    "Медсанчасти №12",
    "Клинике восстановительной медицины №7",
    "Поликлиническом отделении №9",
    "ГАУЗ «Северный учебный диспансер»",
]

MONTHS_GEN: List[str] = [
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
]

CLINICAL_EPONYMS: List[str] = [
    "проба Ромберга устойчива",
    "симптом Пастернацкого отрицательный с обеих сторон",
    "оценка по шкале Глазго 15 баллов",
    "симптом Кернига отрицательный",
    "индекс Бартела 95 баллов",
    "признаки болезни Бехтерева не выявлены",
    "проба Штанге 42 секунды",
    "симптом Ортнера отрицательный",
]

CLINICAL_SNIPPETS: List[str] = [
    "АД 130/80 мм рт. ст., пульс 74 уд/мин, назначен препарат по 25 мг 2 раза в день на 10 дней",
    "температура 37.4, SpO2 98%, ЧДД 18, назначен курс 500 мг 2 раза в сутки на 5 дней",
    "глюкоза 5.8 ммоль/л, холестерин 6.1, СОЭ 12 мм/ч, контроль через 14 дней",
    "АД 165/95 мм рт. ст., ЧСС 92 уд/мин, после приёма 25 мг давление снизилось через 30 минут",
    "ритм синусовый, ЧСС 68 уд/мин, PQ 0.16 с, QRS 0.08 с, QT 0.38 с, приём 10 мг вечером",
    "гемоглобин 134 г/л, лейкоциты 6.4, тромбоциты 240, рекомендована явка через 7 дней",
    "температура тела 36.7, ЧСС 72 в минуту, АД 125/80, доза 50 мг утром курсом 21 день",
    "АД 140/85 мм рт. ст., пульс 80 уд/мин, фракция выброса 62%, коррекция дозы до 12.5 мг",
]

EMAIL_DOMAINS: List[str] = ["example.org", "example.test", "example.com"]


# ---------------------------------------------------------------------------
# Генераторы вариативных форматов сущностей
# ---------------------------------------------------------------------------


def format_name(person: PersonSpec, case: str, rng: random.Random) -> str:
    """Формирует ФИО или инициалы в заданном падеже."""
    style = rng.choice(["full", "surname_initials_nospace", "surname_initials_space", "initials_first"])
    i1 = person.first_nom[0]
    i2 = person.patronymic_nom[0]

    if case == "gen":
        sn, fn, pt = person.surname_gen, person.first_gen, person.patronymic_gen
    elif case == "dat":
        sn, fn, pt = person.surname_dat, person.first_dat, person.patronymic_dat
    else:
        sn, fn, pt = person.surname_nom, person.first_nom, person.patronymic_nom

    if style == "full":
        return f"{sn} {fn} {pt}"
    if style == "surname_initials_nospace":
        return f"{sn} {i1}.{i2}."
    if style == "surname_initials_space":
        return f"{sn} {i1}. {i2}."
    return f"{i1}.{i2}. {sn}"


def format_date(rng: random.Random) -> str:
    year = rng.choice([2024, 2025, 2026])
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    style = rng.choice(["dot", "iso", "words", "slash"])
    if style == "dot":
        return f"{day:02d}.{month:02d}.{year}"
    if style == "iso":
        return f"{year}-{month:02d}-{day:02d}"
    if style == "words":
        return f"{day} {MONTHS_GEN[month - 1]} {year} г."
    return f"{day:02d}/{month:02d}/{year}"


def format_phone(seq_num: int, rng: random.Random) -> str:
    """Генерирует строго фиктивный номер из серии 900 000-XX-XX / 900 001-XX-XX."""
    block1 = (seq_num // 100) % 10  # 0..9 -> 000..009
    block2 = (seq_num // 10) % 100
    block3 = (seq_num * 7 + 13) % 100
    mid = f"{block1:03d}"
    p2 = f"{block2:02d}"
    p3 = f"{block3:02d}"
    style = rng.choice(["compact_plus", "spaced_plus", "dash_8", "paren_8", "paren_plus", "compact_8"])
    if style == "compact_plus":
        return f"+7900{mid}{p2}{p3}"
    if style == "spaced_plus":
        return f"+7 900 {mid}-{p2}-{p3}"
    if style == "dash_8":
        return f"8-900-{mid}-{p2}-{p3}"
    if style == "paren_8":
        return f"8 (900) {mid}-{p2}-{p3}"
    if style == "paren_plus":
        return f"+7 (900) {mid}-{p2}-{p3}"
    return f"8900{mid}{p2}{p3}"


def format_email(person: PersonSpec, seq_num: int, rng: random.Random) -> str:
    domain = rng.choice(EMAIL_DOMAINS)
    if rng.random() < 0.5:
        return f"{person.email_slug}@{domain}"
    return f"{person.email_slug}{seq_num:02d}@{domain}"


def format_identifier(seq_num: int, rng: random.Random) -> str:
    """Генерирует один из 3 учебных форматов идентификатора (полис, СНИЛС, карта)."""
    kind = rng.choice(["polis", "snils", "card"])
    num6 = f"{seq_num:06d}"
    if kind == "polis":
        prefix = rng.choice(["полис", "полис ОМС"])
        return f"{prefix} 0000 {num6}"
    if kind == "snils":
        a = f"{(seq_num // 100) % 1000:03d}"
        b = f"{seq_num % 1000:03d}"
        c = f"{(seq_num * 3) % 100:02d}"
        return f"СНИЛС 000-{a}-{b} {c}"
    prefix = rng.choice(["карта № УЧ-", "ИБ № УЧ-2026-"])
    return f"{prefix}{seq_num:04d}"


def format_age(rng: random.Random, allow_bare: bool = False) -> str:
    age = rng.randint(19, 89)
    if allow_bare and rng.random() < 0.35:
        return str(age)
    if rng.random() < 0.2:
        return f"{age} г."
    mod100 = age % 100
    mod10 = age % 10
    if 11 <= mod100 <= 14:
        unit = "лет"
    elif mod10 == 1:
        unit = "год"
    elif 2 <= mod10 <= 4:
        unit = "года"
    else:
        unit = "лет"
    return f"{age} {unit}"


# ---------------------------------------------------------------------------
# Построитель размеченного текста из сегментов (гарантирует точные [start, end))
# ---------------------------------------------------------------------------

Segment = str | Tuple[str, str]


def render_segments(segments: Sequence[Segment]) -> Tuple[str, List[Dict[str, Any]]]:
    """Собирает строку и список сущностей с гарантированно точными символьными позициями."""
    chunks: List[str] = []
    entities: List[Dict[str, Any]] = []
    cursor = 0
    for seg in segments:
        if isinstance(seg, str):
            chunks.append(seg)
            cursor += len(seg)
        else:
            label, value = seg
            start = cursor
            end = cursor + len(value)
            chunks.append(value)
            entities.append(
                {
                    "start": start,
                    "end": end,
                    "label": label,
                    "text": value,
                }
            )
            cursor = end
    return "".join(chunks), entities


# ---------------------------------------------------------------------------
# Семейства шаблонов (строго разделены между train, val и test)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TemplateFamily:
    family_id: str
    split: str  # "train" | "val" | "test"
    is_negative: bool
    origin: str  # "user_coauthored" | "synthetic_template"
    description: str
    builder: Callable[[PersonSpec, int, random.Random], List[Segment]]


def _build_positive_families() -> List[TemplateFamily]:
    def tpl_train_outpatient(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        # Основано на Примере 2 (согласовано с пользователем)
        eponym = rng.choice(CLINICAL_EPONYMS)
        ward = rng.randint(101, 415)
        return [
            "Осмотр терапевта от ", ("ДАТА", format_date(rng)), ".\n",
            "У пациентки " if p.gender == "f" else "У пациента ",
            ("ИМЯ", format_name(p, "gen", rng)), " (", ("ВОЗРАСТ", format_age(rng)),
            ", адрес: ", ("МЕСТО", rng.choice(TRAIN_LOCATIONS_NOM)), ") жалобы на слабость и кашель 4 дня.\n",
            "Прикрепление: ", ("ОРГАНИЗАЦИЯ", rng.choice(TRAIN_ORGANIZATIONS_NOM)), ", ",
            ("ИДЕНТИФИКАТОР", format_identifier(idx, rng)), ", кабинет ", str(ward), ".\n",
            "Объективно: ", rng.choice(CLINICAL_SNIPPETS), "; ", eponym, ". ",
            "Контакты: ", ("ТЕЛЕФОН", format_phone(idx, rng)), ", ",
            ("ПОЧТА", format_email(p, idx, rng)), ".",
        ]

    def tpl_train_lab_referral(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        # Основано на Примере 3 (согласовано с пользователем)
        cab = rng.randint(102, 320)
        return [
            "Направление на биохимический анализ от ", ("ДАТА", format_date(rng)), ". ",
            "Пациент: ", ("ИМЯ", format_name(p, "nom", rng)), " (", ("ВОЗРАСТ", format_age(rng)),
            "), проживает в ", ("МЕСТО", rng.choice(TRAIN_LOCATIONS_PREP)), ". ",
            "Основание: ", ("ИДЕНТИФИКАТОР", format_identifier(idx, rng)),
            ", направлен из " if p.gender == "m" else ", направлена из ",
            ("ОРГАНИЗАЦИЯ", rng.choice(TRAIN_ORGANIZATIONS_NOM)), f" в кабинет {cab}. ",
            "Контроль: глюкоза 5.8 ммоль/л, холестерин 6.1. ",
            "Результаты выслать на ", ("ПОЧТА", format_email(p, idx, rng)),
            " или сообщить по ", ("ТЕЛЕФОН", format_phone(idx, rng)), ".",
        ]

    def tpl_train_discharge_short(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        room = rng.randint(1, 28)
        days = rng.randint(5, 16)
        return [
            "Краткая выписка стационара. Дата госпитализации: ", ("ДАТА", format_date(rng)),
            ", дата выписки: ", ("ДАТА", format_date(rng)), ".\n",
            "ФИО: ", ("ИМЯ", format_name(p, "nom", rng)), ", возраст ", ("ВОЗРАСТ", format_age(rng, allow_bare=True)), ".\n",
            "Стационар: ", ("ОРГАНИЗАЦИЯ", rng.choice(TRAIN_ORGANIZATIONS_NOM)), f", палата № {room}. ",
            "Прописка: ", ("МЕСТО", rng.choice(TRAIN_LOCATIONS_NOM)), ". ",
            "Документ: ", ("ИДЕНТИФИКАТОР", format_identifier(idx, rng)), ". ",
            f"Лечение {days} дней, АД 128/78, ЧСС 70. Телефон: ",
            ("ТЕЛЕФОН", format_phone(idx, rng)), ".",
        ]

    def tpl_train_neurology(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        eponym = rng.choice(CLINICAL_EPONYMS)
        return [
            "Консультация невролога (", ("ДАТА", format_date(rng)), "). ",
            "Больному " if p.gender == "m" else "Больной ",
            ("ИМЯ", format_name(p, "dat", rng)), ", ", ("ВОЗРАСТ", format_age(rng)),
            ", рекомендовано МРТ. Наблюдается в ", ("ОРГАНИЗАЦИЯ", rng.choice(TRAIN_ORGANIZATIONS_PREP)),
            " (", ("МЕСТО", rng.choice(TRAIN_LOCATIONS_NOM)), "). ",
            "Учётный номер: ", ("ИДЕНТИФИКАТОР", format_identifier(idx, rng)), ". ",
            f"Неврологический статус: {eponym}, боли 4 балла из 10. ",
            "Почта для заключения: ", ("ПОЧТА", format_email(p, idx, rng)), ".",
        ]

    def tpl_train_vaccination(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        dose = rng.choice(["0.5 мл", "1.0 мл", "0.25 мл"])
        return [
            "Протокол вакцинации от ", ("ДАТА", format_date(rng)), ".\n",
            "Гражданин " if p.gender == "m" else "Гражданка ",
            ("ИМЯ", format_name(p, "nom", rng)), ", ", ("ВОЗРАСТ", format_age(rng)),
            ", место жительства: ", ("МЕСТО", rng.choice(TRAIN_LOCATIONS_NOM)), ".\n",
            "Учреждение: ", ("ОРГАНИЗАЦИЯ", rng.choice(TRAIN_ORGANIZATIONS_NOM)), ". ",
            "Введена доза ", dose, " внутримышечно, наблюдение 30 минут, t 36.6. ",
            "Идентификатор: ", ("ИДЕНТИФИКАТОР", format_identifier(idx, rng)),
            "; связь: ", ("ТЕЛЕФОН", format_phone(idx, rng)),
            " / ", ("ПОЧТА", format_email(p, idx, rng)), ".",
        ]

    def tpl_train_surgery_followup(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        day_n = rng.randint(3, 12)
        return [
            "Перевязочный журнал, запись от ", ("ДАТА", format_date(rng)), ". ",
            "Пациент ", ("ИМЯ", format_name(p, "nom", rng)), " (", ("ВОЗРАСТ", format_age(rng, allow_bare=True)),
            ") явился на " if p.gender == "m" else ") явилась на ",
            f"{day_n}-е сутки после вмешательства. ",
            "Шов сухой, температура 36.8, лейкоциты 7.1. ",
            "Место прикрепления: ", ("ОРГАНИЗАЦИЯ", rng.choice(TRAIN_ORGANIZATIONS_NOM)),
            ", регион: ", ("МЕСТО", rng.choice(TRAIN_LOCATIONS_NOM)), ". ",
            "Тел. ", ("ТЕЛЕФОН", format_phone(idx, rng)), ".",
        ]

    def tpl_train_telemed(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        return [
            "Телемедицинская консультация ", ("ДАТА", format_date(rng)), ".\n",
            "Обращение от ", ("ИМЯ", format_name(p, "gen", rng)), ", возраст ",
            ("ВОЗРАСТ", format_age(rng, allow_bare=True)), ", ", ("МЕСТО", rng.choice(TRAIN_LOCATIONS_NOM)), ".\n",
            "Поликлиника: ", ("ОРГАНИЗАЦИЯ", rng.choice(TRAIN_ORGANIZATIONS_NOM)), ". ",
            "Данные: ", ("ИДЕНТИФИКАТОР", format_identifier(idx, rng)), ". ",
            "По дневнику АД 135/85 утром, пульс 76, приём 5 мг 1 раз в сутки. ",
            "Обратная связь: ", ("ПОЧТА", format_email(p, idx, rng)), ", ",
            ("ТЕЛЕФОН", format_phone(idx, rng)), ".",
        ]

    def tpl_train_ultrasound(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        eponym = rng.choice(CLINICAL_EPONYMS)
        return [
            "Протокол УЗИ органов брюшной полости от ", ("ДАТА", format_date(rng)), ". ",
            "ФИО пациента: ", ("ИМЯ", format_name(p, "nom", rng)), ", ", ("ВОЗРАСТ", format_age(rng)), ". ",
            "Проведено в ", ("ОРГАНИЗАЦИЯ", rng.choice(TRAIN_ORGANIZATIONS_PREP)),
            " (", ("МЕСТО", rng.choice(TRAIN_LOCATIONS_PREP)), "). ",
            "Печень 132 мм, желчный пузырь 68x24 мм, стенка 2.5 мм; ", eponym, ". ",
            "Номер записи: ", ("ИДЕНТИФИКАТОР", format_identifier(idx, rng)), ".",
        ]

    def tpl_train_recipe(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        return [
            "Лист назначений от ", ("ДАТА", format_date(rng)), ".\n",
            "Пациенту " if p.gender == "m" else "Пациентке ",
            ("ИМЯ", format_name(p, "dat", rng)), " (", ("ВОЗРАСТ", format_age(rng)),
            ") назначена терапия 15 мг 2 раза в день на 30 дней.\n",
            "Медучреждение: ", ("ОРГАНИЗАЦИЯ", rng.choice(TRAIN_ORGANIZATIONS_NOM)),
            ", адрес пациента: ", ("МЕСТО", rng.choice(TRAIN_LOCATIONS_NOM)), ". ",
            "Документ: ", ("ИДЕНТИФИКАТОР", format_identifier(idx, rng)),
            ", контактный телефон ", ("ТЕЛЕФОН", format_phone(idx, rng)),
            ", e-mail: ", ("ПОЧТА", format_email(p, idx, rng)), ".",
        ]

    # --- VAL families (4 штуки, не пересекаются с train и test) ---

    def tpl_val_home_visit(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        # Основано на Примере 4 (согласовано с пользователем)
        return [
            "Вызов на дом ", ("ДАТА", format_date(rng)), ". ",
            "Больной " if p.gender == "m" else "Больная ",
            ("ИМЯ", format_name(p, "nom", rng)), ", ", ("ВОЗРАСТ", format_age(rng)),
            ", адрес выезда: ", ("МЕСТО", rng.choice(VAL_LOCATIONS_NOM)), ". ",
            "Медицинская запись: ", ("ИДЕНТИФИКАТОР", format_identifier(idx, rng)),
            ", участок ", ("ОРГАНИЗАЦИЯ", rng.choice(VAL_ORGANIZATIONS_NOM)), ". ",
            "Зафиксировано ", rng.choice(CLINICAL_SNIPPETS), ". ",
            "Телефон родственников: ", ("ТЕЛЕФОН", format_phone(idx, rng)),
            ", почта: ", ("ПОЧТА", format_email(p, idx, rng)), ".",
        ]

    def tpl_val_cardio_check(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        eponym = rng.choice(CLINICAL_EPONYMS)
        return [
            "Кардиологический осмотр (", ("ДАТА", format_date(rng)), ").\n",
            "Обратился " if p.gender == "m" else "Обратилась ",
            ("ИМЯ", format_name(p, "nom", rng)), ", возраст ", ("ВОЗРАСТ", format_age(rng, allow_bare=True)),
            ", проживает в ", ("МЕСТО", rng.choice(VAL_LOCATIONS_PREP)), ".\n",
            "Клиника: ", ("ОРГАНИЗАЦИЯ", rng.choice(VAL_ORGANIZATIONS_NOM)),
            "; ", ("ИДЕНТИФИКАТОР", format_identifier(idx, rng)), ". ",
            f"ЭхоКГ: ФВ 59%, АД 145/90, {eponym}. ",
            "Уведомление направить на ", ("ПОЧТА", format_email(p, idx, rng)),
            " или ", ("ТЕЛЕФОН", format_phone(idx, rng)), ".",
        ]

    def tpl_val_physio(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        sessions = rng.randint(6, 15)
        return [
            "Карта физиотерапии от ", ("ДАТА", format_date(rng)), ". ",
            "Пациента ", ("ИМЯ", format_name(p, "gen", rng)), " (", ("ВОЗРАСТ", format_age(rng)),
            ") направили в ", ("ОРГАНИЗАЦИЯ", rng.choice(VAL_ORGANIZATIONS_NOM)),
            " по адресу ", ("МЕСТО", rng.choice(VAL_LOCATIONS_NOM)), ". ",
            f"Назначено {sessions} процедур по 15 минут. ",
            "Идентификация: ", ("ИДЕНТИФИКАТОР", format_identifier(idx, rng)),
            ". Тел.: ", ("ТЕЛЕФОН", format_phone(idx, rng)), ".",
        ]

    def tpl_val_sick_leave(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        return [
            "Сведения о нетрудоспособности.\n",
            "Открыт ", ("ДАТА", format_date(rng)), ", явка ", ("ДАТА", format_date(rng)), ".\n",
            "Получатель: ", ("ИМЯ", format_name(p, "nom", rng)), ", ", ("ВОЗРАСТ", format_age(rng)),
            ", ", ("МЕСТО", rng.choice(VAL_LOCATIONS_NOM)), ". ",
            "Выдан в ", ("ОРГАНИЗАЦИЯ", rng.choice(VAL_ORGANIZATIONS_PREP)),
            " (", ("ИДЕНТИФИКАТОР", format_identifier(idx, rng)), "). ",
            "t 37.9, SpO2 97%, покой 7 дней. Почта: ", ("ПОЧТА", format_email(p, idx, rng)), ".",
        ]

    # --- TEST families (5 штук, не пересекаются с train и val) ---

    def tpl_test_user_epicrisis(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        # Основано на Примере 1 пользователя (первый образец будет максимально близок к оригиналу!)
        room = rng.randint(5, 24)
        return [
            "Выписной эпикриз от ", ("ДАТА", format_date(rng)), ". ",
            "Пациент: ", ("ИМЯ", format_name(p, "nom", rng)), ", возраст ",
            ("ВОЗРАСТ", format_age(rng, allow_bare=True)), ", проживает: ",
            ("МЕСТО", rng.choice(TEST_LOCATIONS_NOM)), ". ",
            "Документ: ", ("ИДЕНТИФИКАТОР", format_identifier(idx, rng)), ". ",
            "Наблюдался в " if p.gender == "m" else "Наблюдалась в ",
            ("ОРГАНИЗАЦИЯ", rng.choice(TEST_ORGANIZATIONS_PREP)), f" в палате № {room}. ",
            "При осмотре ", rng.choice(CLINICAL_SNIPPETS), ". ",
            "Для связи: ", ("ТЕЛЕФОН", format_phone(idx, rng)), ", ",
            ("ПОЧТА", format_email(p, idx, rng)), ".",
        ]

    def tpl_test_ecg_protocol(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        # Основано на Примере 5 (согласовано с пользователем)
        return [
            "Протокол ЭКГ от ", ("ДАТА", format_date(rng)), ".\n",
            "Обследуемый: " if p.gender == "m" else "Обследуемая: ",
            ("ИМЯ", format_name(p, "nom", rng)), ", ", ("ВОЗРАСТ", format_age(rng)),
            ", направлен из " if p.gender == "m" else ", направлена из ",
            ("МЕСТО", rng.choice(TEST_LOCATIONS_NOM)), " в ",
            ("ОРГАНИЗАЦИЯ", rng.choice(TEST_ORGANIZATIONS_NOM)), ".\n",
            "Идентификатор: ", ("ИДЕНТИФИКАТОР", format_identifier(idx, rng)), ".\n",
            "Заключение: ритм синусовый, ЧСС 68 уд/мин, PQ 0.16 с, QRS 0.08 с, QT 0.38 с. "
            "Рекомендован приём 10 мг вечером и повторный контроль. Связь: ",
            ("ТЕЛЕФОН", format_phone(idx, rng)), ", ", ("ПОЧТА", format_email(p, idx, rng)), ".",
        ]

    def tpl_test_endo_consult(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        eponym = rng.choice(CLINICAL_EPONYMS)
        return [
            "Заключение эндокринолога от ", ("ДАТА", format_date(rng)), ". ",
            "Пациенту " if p.gender == "m" else "Пациентке ",
            ("ИМЯ", format_name(p, "dat", rng)), " (", ("ВОЗРАСТ", format_age(rng)),
            ", регион проживания: ", ("МЕСТО", rng.choice(TEST_LOCATIONS_NOM)), ") скорректирована схема: 500 мг 2 раза в сутки. ",
            "Гликированный гемоглобин 6.4%, ТТГ 2.1 мМЕ/л; ", eponym, ". ",
            "База наблюдения: ", ("ОРГАНИЗАЦИЯ", rng.choice(TEST_ORGANIZATIONS_NOM)),
            ", учёт: ", ("ИДЕНТИФИКАТОР", format_identifier(idx, rng)), ". ",
            "Контакт: ", ("ТЕЛЕФОН", format_phone(idx, rng)), ".",
        ]

    def tpl_test_emergency_sheet(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        return [
            "Лист приёмного отделения — ", ("ДАТА", format_date(rng)), ".\n",
            "Доставлен " if p.gender == "m" else "Доставлена ",
            ("ИМЯ", format_name(p, "nom", rng)), ", возраст ", ("ВОЗРАСТ", format_age(rng, allow_bare=True)),
            ", из ", ("МЕСТО", rng.choice(TEST_LOCATIONS_NOM)), " в ",
            ("ОРГАНИЗАЦИЯ", rng.choice(TEST_ORGANIZATIONS_NOM)), ".\n",
            "Регистрация: ", ("ИДЕНТИФИКАТОР", format_identifier(idx, rng)), ". ",
            "Сатурация 96%, АД 150/90, пульс 88, ЭКГ без острых очаговых изменений. ",
            "Эл. почта для выписки: ", ("ПОЧТА", format_email(p, idx, rng)),
            "; телефон: ", ("ТЕЛЕФОН", format_phone(idx, rng)), ".",
        ]

    def tpl_test_rehab_plan(p: PersonSpec, idx: int, rng: random.Random) -> List[Segment]:
        eponym = rng.choice(CLINICAL_EPONYMS)
        return [
            "План реабилитации (", ("ДАТА", format_date(rng)), "). ",
            "Для ", ("ИМЯ", format_name(p, "gen", rng)), ", ", ("ВОЗРАСТ", format_age(rng)),
            ", составлена программа ЛФК на 14 дней в ",
            ("ОРГАНИЗАЦИЯ", rng.choice(TEST_ORGANIZATIONS_PREP)),
            " (", ("МЕСТО", rng.choice(TEST_LOCATIONS_PREP)), "). ",
            f"Начальный контроль: {eponym}, пульс покоя 71 уд/мин. ",
            "Идентификационные данные: ", ("ИДЕНТИФИКАТОР", format_identifier(idx, rng)),
            ", связь ", ("ПОЧТА", format_email(p, idx, rng)), ".",
        ]

    return [
        TemplateFamily("train_outpatient", "train", False, "user_coauthored", "Первичный осмотр терапевта с переносами и склонением", tpl_train_outpatient),
        TemplateFamily("train_lab_referral", "train", False, "user_coauthored", "Направление в лабораторию", tpl_train_lab_referral),
        TemplateFamily("train_discharge_short", "train", False, "synthetic_template", "Краткая выписка стационара с двумя датами", tpl_train_discharge_short),
        TemplateFamily("train_neurology", "train", False, "synthetic_template", "Консультация невролога с эпонимом", tpl_train_neurology),
        TemplateFamily("train_vaccination", "train", False, "synthetic_template", "Протокол вакцинации", tpl_train_vaccination),
        TemplateFamily("train_surgery_followup", "train", False, "synthetic_template", "Перевязочный журнал", tpl_train_surgery_followup),
        TemplateFamily("train_telemed", "train", False, "synthetic_template", "Телемедицинская консультация", tpl_train_telemed),
        TemplateFamily("train_ultrasound", "train", False, "synthetic_template", "Протокол УЗИ с размерами органов", tpl_train_ultrasound),
        TemplateFamily("train_recipe", "train", False, "synthetic_template", "Лист назначений с дательным падежом", tpl_train_recipe),
        TemplateFamily("val_home_visit", "val", False, "user_coauthored", "Вызов врача на дом", tpl_val_home_visit),
        TemplateFamily("val_cardio_check", "val", False, "synthetic_template", "Кардиологический осмотр", tpl_val_cardio_check),
        TemplateFamily("val_physio", "val", False, "synthetic_template", "Карта физиотерапии", tpl_val_physio),
        TemplateFamily("val_sick_leave", "val", False, "synthetic_template", "Сведения о нетрудоспособности", tpl_val_sick_leave),
        TemplateFamily("test_user_epicrisis", "test", False, "user_coauthored", "Выписной эпикриз (на основе Примера 1 пользователя)", tpl_test_user_epicrisis),
        TemplateFamily("test_ecg_protocol", "test", False, "user_coauthored", "Протокол ЭКГ", tpl_test_ecg_protocol),
        TemplateFamily("test_endo_consult", "test", False, "synthetic_template", "Заключение эндокринолога", tpl_test_endo_consult),
        TemplateFamily("test_emergency_sheet", "test", False, "synthetic_template", "Лист приёмного отделения", tpl_test_emergency_sheet),
        TemplateFamily("test_rehab_plan", "test", False, "synthetic_template", "План реабилитации", tpl_test_rehab_plan),
    ]


def _build_negative_families() -> List[TemplateFamily]:
    def neg_train_vitals(_p: PersonSpec, _idx: int, rng: random.Random) -> List[Segment]:
        t = rng.choice(["36.6", "36.8", "37.2", "37.5"])
        bp = rng.choice(["120/75", "125/80", "130/85", "118/72"])
        hr = rng.randint(62, 86)
        days = rng.randint(5, 14)
        return [
            f"Состояние удовлетворительное. Температура тела {t}, АД {bp} мм рт. ст., "
            f"ЧСС {hr} уд/мин. Дыхание везикулярное, хрипов нет. "
            f"Рекомендовано продолжить базовую схему по 20 мг 1 раз утром в течение {days} дней."
        ]

    def neg_train_blood_lab(_p: PersonSpec, _idx: int, rng: random.Random) -> List[Segment]:
        hb = rng.randint(122, 152)
        wbc = round(rng.uniform(4.5, 8.9), 1)
        esr = rng.randint(4, 18)
        eponym = rng.choice(CLINICAL_EPONYMS)
        return [
            f"Общий анализ крови: гемоглобин {hb} г/л, лейкоциты {wbc}, СОЭ {esr} мм/ч, "
            f"тромбоциты 235. Клинически: {eponym}. Отклонений, требующих экстренной коррекции, нет."
        ]

    def neg_train_imaging(_p: PersonSpec, _idx: int, rng: random.Random) -> List[Segment]:
        size = rng.randint(18, 34)
        dose = rng.choice(["25 мг", "50 мг", "100 мг"])
        return [
            f"Рентгенография органов грудной клетки: лёгочные поля прозрачные, очаговых теней нет, "
            f"средостение не смещено, поперечник сердца в норме ({size}%). "
            f"Продолжить ингаляции и поддерживающую терапию {dose} дважды в сутки."
        ]

    def neg_train_neuro(_p: PersonSpec, _idx: int, rng: random.Random) -> List[Segment]:
        eponym = rng.choice(CLINICAL_EPONYMS)
        score = rng.randint(2, 5)
        return [
            f"Неврологический статус: сознание ясное, менингеальных знаков нет, {eponym}. "
            f"Мышечная сила 5 баллов, чувствительность сохранена, болевой синдром {score} балла по ВАШ. "
            f"Повторная оценка динамики через 10 суток."
        ]

    def neg_val_biochem(_p: PersonSpec, _idx: int, rng: random.Random) -> List[Segment]:
        glu = round(rng.uniform(4.4, 6.2), 1)
        chol = round(rng.uniform(4.1, 6.4), 1)
        alt = rng.randint(14, 38)
        return [
            f"Биохимический профиль: глюкоза {glu} ммоль/л, общий холестерин {chol} ммоль/л, "
            f"АЛТ {alt} Ед/л, креатинин 82 мкмоль/л. Диета с ограничением соли до 5 г в сутки, "
            f"контроль липидограммы через 30 дней."
        ]

    def neg_val_therapy(_p: PersonSpec, _idx: int, rng: random.Random) -> List[Segment]:
        eponym = rng.choice(CLINICAL_EPONYMS)
        hr = rng.randint(64, 82)
        return [
            f"Жалобы на умеренную усталость после нагрузки в течение 3 дней.\n"
            f"Объективно: SpO2 99%, ЧСС {hr} в минуту, {eponym}.\n"
            f"Назначен питьевой режим 1.5 литра в сутки и контроль давления 2 раза в день."
        ]

    def neg_test_user_clean(_p: PersonSpec, _idx: int, rng: random.Random) -> List[Segment]:
        # Основано на Примере 6 (согласовано с пользователем)
        day = rng.randint(5, 10)
        hb = rng.randint(128, 148)
        wbc = round(rng.uniform(4.8, 7.2), 1)
        esr = rng.randint(5, 14)
        return [
            f"Повторная явка на {day}-е сутки терапии. Самочувствие удовлетворительное, "
            f"температура тела 36.6, АД 120/75 мм рт. ст., пульс 70 уд/мин. "
            f"В общем анализе крови гемоглобин {hb} г/л, лейкоциты {wbc}, СОЭ {esr} мм/ч. "
            f"Продолжить базовый приём по 20 мг 1 раз утром в течение 14 дней."
        ]

    def neg_test_ecg_clean(_p: PersonSpec, _idx: int, rng: random.Random) -> List[Segment]:
        eponym = rng.choice(CLINICAL_EPONYMS)
        hr = rng.randint(60, 78)
        return [
            f"Суточное мониторирование ЭКГ: базовый ритм синусовый, средняя ЧСС {hr} уд/мин, "
            f"PQ 0.15 с, QRS 0.08 с, пауз более 2.0 с не зарегистрировано. "
            f"Дополнительно: {eponym}. Экстренных показаний к госпитализации нет."
        ]

    return [
        TemplateFamily("neg_train_vitals", "train", True, "synthetic_template", "Отрицательная: витальные показатели", neg_train_vitals),
        TemplateFamily("neg_train_blood_lab", "train", True, "synthetic_template", "Отрицательная: общий анализ крови + эпоним", neg_train_blood_lab),
        TemplateFamily("neg_train_imaging", "train", True, "synthetic_template", "Отрицательная: рентгенография", neg_train_imaging),
        TemplateFamily("neg_train_neuro", "train", True, "synthetic_template", "Отрицательная: неврологический статус + эпоним", neg_train_neuro),
        TemplateFamily("neg_val_biochem", "val", True, "synthetic_template", "Отрицательная: биохимия", neg_val_biochem),
        TemplateFamily("neg_val_therapy", "val", True, "synthetic_template", "Отрицательная: жалобы и рекомендации", neg_val_therapy),
        TemplateFamily("neg_test_user_clean", "test", True, "user_coauthored", "Отрицательная: повторная явка (Пример 6)", neg_test_user_clean),
        TemplateFamily("neg_test_ecg_clean", "test", True, "synthetic_template", "Отрицательная: холтер ЭКГ + эпоним", neg_test_ecg_clean),
    ]


# ---------------------------------------------------------------------------
# Проверки безопасности и целостности корпуса
# ---------------------------------------------------------------------------

FORBIDDEN_EMAIL_DOMAINS = re.compile(
    r"@(?:gmail\.com|mail\.ru|yandex\.ru|bk\.ru|inbox\.ru|list\.ru|rambler\.ru)",
    re.IGNORECASE,
)
SUSPICIOUS_PHONE = re.compile(r"(?:\+7|8)[\s\-\(]*(?!900)\d{3}[\s\-\)]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}")


def verify_corpus(records: Sequence[Dict[str, Any]], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Выполняет полный набор автоматических проверок качества и безопасности корпуса."""
    assert len(records) >= cfg["min_total_records"], (
        f"Записей {len(records)} меньше минимума {cfg['min_total_records']}"
    )

    neg_count = sum(1 for r in records if r["is_negative"])
    assert neg_count >= cfg["min_negative_records"], (
        f"Отрицательных записей {neg_count} меньше минимума {cfg['min_negative_records']}"
    )

    split_groups: Dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_families: Dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    class_counts_total: Counter[str] = Counter()
    class_counts_by_split: Dict[str, Counter[str]] = {
        "train": Counter(),
        "val": Counter(),
        "test": Counter(),
    }
    split_record_counts: Dict[str, Dict[str, int]] = {
        "train": {"total": 0, "positive": 0, "negative": 0},
        "val": {"total": 0, "positive": 0, "negative": 0},
        "test": {"total": 0, "positive": 0, "negative": 0},
    }

    for rec in records:
        text = rec["text"]
        entities = rec["entities"]
        split = rec["split"]

        # 1. Проверка безопасности (нет реальных почтовых доменов и реальных телефонных префиксов)
        if FORBIDDEN_EMAIL_DOMAINS.search(text):
            raise AssertionError(f"Обнаружен запрещённый почтовый домен в записи {rec['id']}")
        if SUSPICIOUS_PHONE.search(text):
            raise AssertionError(f"Обнаружен телефон вне фиктивной серии 900 в записи {rec['id']}")

        # 2. Проверка допустимости и отсутствия пересечений символьных диапазонов
        validate_entities(text, entities)

        # 3. Проверка точного двустороннего преобразования char spans <-> BIO
        reconstructed = bio_to_char_spans(text, rec["token_offsets"], rec["bio_tags"])
        expected_sorted = sorted(entities, key=lambda e: (e["start"], e["end"]))
        if reconstructed != expected_sorted:
            raise AssertionError(
                f"Несовпадение при восстановлении BIO -> spans в записи {rec['id']}:\n"
                f"expected={expected_sorted}\nreconstructed={reconstructed}"
            )

        if rec["is_negative"] and len(entities) != 0:
            raise AssertionError(f"Отрицательная запись {rec['id']} содержит сущности!")

        split_groups[split].add(rec["group_id"])
        split_families[split].add(rec["template_family"])
        split_record_counts[split]["total"] += 1
        split_record_counts[split]["negative" if rec["is_negative"] else "positive"] += 1

        for ent in entities:
            class_counts_total[ent["label"]] += 1
            class_counts_by_split[split][ent["label"]] += 1

    # 4. Отсутствие пересечения групп (patient_id) и семейств шаблонов между выборками
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        group_inter = split_groups[a] & split_groups[b]
        family_inter = split_families[a] & split_families[b]
        assert not group_inter, f"Утечка group_id между {a} и {b}: {group_inter}"
        assert not family_inter, f"Утечка template_family между {a} и {b}: {family_inter}"

    # 5. Квота сущностей по каждому классу
    for cls in ENTITY_CLASSES:
        total_c = class_counts_total[cls]
        assert total_c >= cfg["min_entities_per_class"], (
            f"Класс {cls} имеет только {total_c} сущностей (минимум {cfg['min_entities_per_class']})"
        )
        for split in ("train", "val", "test"):
            assert class_counts_by_split[split][cls] > 0, (
                f"Класс {cls} отсутствует в выборке {split}"
            )

    return {
        "total_records": len(records),
        "positive_records": len(records) - neg_count,
        "negative_records": neg_count,
        "split_record_counts": split_record_counts,
        "group_counts_by_split": {k: len(v) for k, v in split_groups.items()},
        "template_families_by_split": {k: sorted(v) for k, v in split_families.items()},
        "entity_counts_total": {cls: class_counts_total[cls] for cls in ENTITY_CLASSES},
        "entity_counts_by_split": {
            split: {cls: class_counts_by_split[split][cls] for cls in ENTITY_CLASSES}
            for split in ("train", "val", "test")
        },
        "total_entities": sum(class_counts_total.values()),
        "bio_label_count": len(BIO_LABELS),
        "checks_passed": {
            "no_forbidden_real_contacts": True,
            "valid_non_overlapping_char_spans": True,
            "exact_bio_roundtrip": True,
            "disjoint_groups_across_splits": True,
            "disjoint_template_families_across_splits": True,
            "all_class_quotas_met": True,
        },
    }


def make_user_exact_record(rec_id: str) -> Dict[str, Any]:
    """Создаёт эталонную запись на основе согласованного Примера 1 пользователя."""
    segments: List[Segment] = [
        "Выписной эпикриз от ", ("ДАТА", "14.12.2026"), ". ",
        "Пациент: ", ("ИМЯ", "Ящерко Я.И."), ", возраст ", ("ВОЗРАСТ", "25"),
        ", проживает: ", ("МЕСТО", "ул.Ленина 10"), ". ",
        "Документ: ", ("ИДЕНТИФИКАТОР", "СНИЛС 000-000-010 01"), ". ",
        "Наблюдался в ", ("ОРГАНИЗАЦИЯ", "ГБ №4"), " в палате № 14. ",
        "При осмотре АД 130/80 мм рт. ст., пульс 74 уд/мин, назначен препарат по 25 мг 2 раза в день на 10 дней. ",
        "Для связи: ", ("ТЕЛЕФОН", "+79000000101"), ", ", ("ПОЧТА", "yash@example.org"), ".",
    ]
    text, entities = render_segments(segments)
    tokens, offsets, bio_tags = char_spans_to_bio(text, entities)
    return {
        "id": rec_id,
        "split": "test",
        "group_id": "PAT-TEST-001",
        "template_family": "test_user_epicrisis",
        "origin": "user_coauthored",
        "is_negative": False,
        "text": text,
        "entities": entities,
        "tokens": tokens,
        "token_offsets": [list(pair) for pair in offsets],
        "bio_tags": bio_tags,
    }


def generate_corpus(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    rng = random.Random(seed)

    pos_families = _build_positive_families()
    neg_families = _build_negative_families()

    people_by_split = {
        "train": TRAIN_PEOPLE,
        "val": VAL_PEOPLE,
        "test": TEST_PEOPLE,
    }

    records: List[Dict[str, Any]] = []
    seq_counter = 102  # 101 зарезервирован за эталонным Примером 1

    for split in ("train", "val", "test"):
        pos_target = int(cfg["split_counts"][split]["positive"])
        neg_target = int(cfg["split_counts"][split]["negative"])
        split_pos_fams = [f for f in pos_families if f.split == split]
        split_neg_fams = [f for f in neg_families if f.split == split]
        split_people = people_by_split[split]

        # Добавляем точную запись из Примера 1 пользователя в test
        pos_start_idx = 0
        if split == "test":
            records.append(make_user_exact_record("REC-TEST-P001"))
            pos_start_idx = 1

        for i in range(pos_start_idx, pos_target):
            fam = split_pos_fams[i % len(split_pos_fams)]
            person_idx = i % len(split_people)
            person = split_people[person_idx]
            group_id = f"PAT-{split.upper()}-{person_idx + 1:03d}"

            segments = fam.builder(person, seq_counter, rng)
            text, entities = render_segments(segments)
            tokens, offsets, bio_tags = char_spans_to_bio(text, entities)

            records.append(
                {
                    "id": f"REC-{split.upper()}-P{i + 1:03d}",
                    "split": split,
                    "group_id": group_id,
                    "template_family": fam.family_id,
                    "origin": fam.origin,
                    "is_negative": False,
                    "text": text,
                    "entities": entities,
                    "tokens": tokens,
                    "token_offsets": [list(pair) for pair in offsets],
                    "bio_tags": bio_tags,
                }
            )
            seq_counter += 1

        for j in range(neg_target):
            fam = split_neg_fams[j % len(split_neg_fams)]
            group_id = f"NEG-{split.upper()}-{j + 1:03d}"
            dummy_person = split_people[j % len(split_people)]
            segments = fam.builder(dummy_person, seq_counter, rng)
            text, entities = render_segments(segments)
            tokens, offsets, bio_tags = char_spans_to_bio(text, entities)

            records.append(
                {
                    "id": f"REC-{split.upper()}-N{j + 1:03d}",
                    "split": split,
                    "group_id": group_id,
                    "template_family": fam.family_id,
                    "origin": fam.origin,
                    "is_negative": True,
                    "text": text,
                    "entities": entities,
                    "tokens": tokens,
                    "token_offsets": [list(pair) for pair in offsets],
                    "bio_tags": bio_tags,
                }
            )
            seq_counter += 1

    # Проверяем корпус до записи на диск
    stats = verify_corpus(records, cfg)

    # Сохраняем JSONL-файлы
    out_cfg = cfg["outputs"]
    all_path = Path(out_cfg["all_jsonl"])
    all_path.parent.mkdir(parents=True, exist_ok=True)

    def write_jsonl(path: Path, items: Sequence[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    write_jsonl(all_path, records)
    for split in ("train", "val", "test"):
        split_items = [r for r in records if r["split"] == split]
        write_jsonl(Path(out_cfg[f"{split}_jsonl"]), split_items)

    # Контрольная сумма SHA-256 для воспроизводимости
    sha256 = hashlib.sha256(all_path.read_bytes()).hexdigest()
    stats["seed"] = seed
    stats["scheme"] = cfg["scheme"]
    stats["grouping_strategy"] = cfg["grouping_strategy"]
    stats["sha256_all_jsonl"] = sha256

    stats_path = Path(out_cfg["stats_json"])
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # Сохраняем реестр шаблонов и seed (требование раздела 3 лабораторной)
    templates_snapshot = {
        "seed": seed,
        "scheme": cfg["scheme"],
        "entity_classes": list(ENTITY_CLASSES),
        "bio_labels": list(BIO_LABELS),
        "positive_template_families": [
            {
                "family_id": f.family_id,
                "split": f.split,
                "origin": f.origin,
                "description": f.description,
            }
            for f in pos_families
        ],
        "negative_template_families": [
            {
                "family_id": f.family_id,
                "split": f.split,
                "origin": f.origin,
                "description": f.description,
            }
            for f in neg_families
        ],
    }
    Path(out_cfg["templates_json"]).write_text(
        json.dumps(templates_snapshot, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return stats


def main() -> None:
    stats = generate_corpus(Path("configs/data_config.yaml"))
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
