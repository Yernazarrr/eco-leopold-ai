# -*- coding: utf-8 -*-
"""
Предметная область ECO-Leopold-AI.

Здесь заданы пять компонентов окружающей среды и восемь категорий
типичных воздействий ИТ-проектов (таблицы 2.1, 2.2 диссертации),
а также знаки воздействий и базовая матрица Леопольда 5 x 8 (таблица 2.3).

Идентификаторы — латиницей (для совместимости с кодом и GitHub),
русские названия хранятся отдельно для отчётов и подписей.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List

# --- Пять компонентов окружающей среды (порядок фиксирован) -----------------
COMPONENTS: List[str] = [
    "atmosphere", "hydrosphere", "lithosphere", "biosphere", "anthroposphere",
]
COMPONENT_RU: Dict[str, str] = {
    "atmosphere": "Атмосфера",
    "hydrosphere": "Гидросфера",
    "lithosphere": "Литосфера",
    "biosphere": "Биосфера",
    "anthroposphere": "Антропосфера",
}

# --- Восемь категорий воздействий (таблица 2.2) -----------------------------
# sign: знак воздействия по умолчанию (+1, -1 или 0 для нейтрального/смешанного)
@dataclass(frozen=True)
class ImpactCategory:
    code: str        # K1..K8
    name_ru: str
    default_sign: int

CATEGORIES: List[ImpactCategory] = [
    ImpactCategory("K1", "Энергопотребление", -1),
    ImpactCategory("K2", "Охлаждение", -1),
    ImpactCategory("K3", "Электронные отходы", -1),
    ImpactCategory("K4", "Инфраструктура", -1),
    ImpactCategory("K5", "Удалённая работа и сетевые эффекты", +1),
    ImpactCategory("K6", "Замещение физических процессов", +1),
    ImpactCategory("K7", "Цифровизация мониторинга", +1),
    ImpactCategory("K8", "Поведенческое влияние", +1),
]
CATEGORY_CODES: List[str] = [c.code for c in CATEGORIES]

# --- Категории экологической чувствительности проекта (классификатор) -------
SENSITIVITY_CLASSES: List[str] = ["I", "II", "III", "IV"]
SENSITIVITY_RU: Dict[str, str] = {
    "I": "очень высокая",
    "II": "высокая",
    "III": "средняя",
    "IV": "низкая",
}

# --- Базовая (эталонная) матрица Леопольда 5 x 8, таблица 2.3 ----------------
# Формат ячейки: (M, I, sign), где
#   M — величина воздействия (1..10), I — значимость (1..10), sign — знак.
# Строки — категории K1..K8, столбцы — компоненты в порядке COMPONENTS.
# Значения взяты из таблицы 2.3 диссертации («M/I знак»).
BASE_MATRIX: Dict[str, List[tuple]] = {
    # K        atmosphere    hydrosphere   lithosphere   biosphere     anthroposphere
    "K1": [(8, 8, -1), (2, 3, -1), (1, 2, -1), (3, 4, -1), (4, 5, -1)],
    "K2": [(6, 6, -1), (7, 7, -1), (1, 2, -1), (2, 3, -1), (3, 4, -1)],
    "K3": [(3, 4, -1), (2, 3, -1), (9, 9, -1), (5, 6, -1), (5, 6, -1)],
    "K4": [(4, 3, -1), (5, 4, -1), (8, 7, -1), (6, 6, -1), (4, 5, -1)],
    "K5": [(6, 7, +1), (1, 1, 0), (1, 1, 0), (1, 1, 0), (7, 8, +1)],
    "K6": [(8, 8, +1), (3, 4, +1), (4, 5, +1), (2, 3, +1), (6, 7, +1)],
    "K7": [(7, 7, +1), (6, 7, +1), (2, 3, +1), (8, 8, +1), (7, 7, +1)],
    "K8": [(5, 6, +1), (2, 3, +1), (3, 4, +1), (3, 4, +1), (8, 8, +1)],
}

# --- Подмножество системы экологических индикаторов (таблица 2.1) -----------
# Используется классификатором и для описания проекта. direction: min|max.
@dataclass(frozen=True)
class Indicator:
    code: str
    name_ru: str
    unit: str
    direction: str        # "min" — меньше лучше, "max" — больше лучше
    standard: str

INDICATORS: List[Indicator] = [
    Indicator("A1", "Прямые выбросы парниковых газов (Scope 1)", "т CO2-эквивалента/год", "min", "GHG Protocol / SDG 13"),
    Indicator("A2", "Косвенные выбросы от электроэнергии (Scope 2)", "т CO2-эквивалента/год", "min", "GHG Protocol / SDG 7, 13"),
    Indicator("A3", "Выбросы в цепочке поставок (Scope 3)", "т CO2-эквивалента/год", "min", "GHG Protocol / SDG 12, 13"),
    Indicator("H1", "Потребление воды (охлаждение, обслуживание)", "кубических метров/год", "min", "GRI 303 / SDG 6"),
    Indicator("H3", "Эффект водосбережения через цифровизацию", "кубических метров/год", "max", "FAO AQUASTAT / SDG 6"),
    Indicator("L2", "Объём электронных отходов", "тонн/год", "min", "UN E-Waste Monitor / SDG 12"),
    Indicator("L3", "Доля переработки электронных отходов", "процентов", "max", "GRI 306 / SDG 12"),
    Indicator("B1", "Влияние на биоразнообразие (Mean Species Abundance)", "индекс", "max", "GLOBIO / SDG 15"),
    Indicator("S1", "Социальный охват цифрового сервиса", "число пользователей", "max", "GRI 413 / SDG 11"),
]

def category_by_code(code: str) -> ImpactCategory:
    """Вернуть категорию воздействия по её коду (K1..K8)."""
    for c in CATEGORIES:
        if c.code == code:
            return c
    raise KeyError(code)
