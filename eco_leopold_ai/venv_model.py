# -*- coding: utf-8 -*-
"""
Многомерная модель экологической ценности V_Env.

Нормирование индикаторов (формулы 2.1–2.2 диссертации):
    для индикаторов «больше — лучше» (max):
        n(x) = (x - x_min) / (x_max - x_min)
    для индикаторов «меньше — лучше» (min):
        n(x) = (x_max - x) / (x_max - x_min)

Итоговый показатель экологической ценности (формула 2.3):
    V_Env = 0,5 * (1 + sum_c w_c * A_c),   sum_c w_c = 1,   A_c in [-1; +1]

Значение V_Env лежит в [0; 1]: выше 0,5 — экологически положительный
проект, ниже 0,5 — отрицательный, 0,5 — нейтральный.
"""
from __future__ import annotations
from typing import Dict
import numpy as np

from .domain import COMPONENTS


def normalize_indicator(x: float, x_min: float, x_max: float, direction: str) -> float:
    """Нормировать значение индикатора к диапазону [0; 1] (формулы 2.1–2.2)."""
    if x_max == x_min:
        return 0.5
    if direction == "max":
        v = (x - x_min) / (x_max - x_min)
    else:  # "min"
        v = (x_max - x) / (x_max - x_min)
    return float(np.clip(v, 0.0, 1.0))


def v_env(aggregated: Dict[str, float], weights: Dict[str, float]) -> float:
    """Вычислить V_Env по агрегированным воздействиям A_c и весам w_c (формула 2.3)."""
    s = sum(weights[c] * aggregated[c] for c in COMPONENTS)
    return float(np.clip(0.5 * (1.0 + s), 0.0, 1.0))


def interpret(value: float) -> str:
    """Качественная интерпретация значения V_Env."""
    if value >= 0.66:
        return "выраженно положительная экологическая ценность"
    if value >= 0.55:
        return "умеренно положительная экологическая ценность"
    if value > 0.45:
        return "нейтральная экологическая ценность"
    if value > 0.34:
        return "умеренно отрицательная экологическая ценность"
    return "выраженно отрицательная экологическая ценность"
