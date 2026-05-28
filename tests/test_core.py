# -*- coding: utf-8 -*-
"""Базовые тесты ядра модели (pytest)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from eco_leopold_ai.domain import COMPONENTS, CATEGORY_CODES
from eco_leopold_ai.ahp import AHPEngine
from eco_leopold_ai.leopold_matrix import LeopoldMatrix
from eco_leopold_ai.venv_model import v_env, normalize_indicator, interpret


def test_venv_neutral():
    # при нулевых воздействиях V_Env = 0,5 (нейтральный уровень)
    agg = {c: 0.0 for c in COMPONENTS}
    w = {c: 1 / len(COMPONENTS) for c in COMPONENTS}
    assert abs(v_env(agg, w) - 0.5) < 1e-9


def test_venv_bounds():
    w = {c: 1 / len(COMPONENTS) for c in COMPONENTS}
    assert v_env({c: 1.0 for c in COMPONENTS}, w) == 1.0
    assert v_env({c: -1.0 for c in COMPONENTS}, w) == 0.0


def test_normalize_direction():
    assert normalize_indicator(10, 0, 10, "max") == 1.0
    assert normalize_indicator(10, 0, 10, "min") == 0.0
    assert abs(normalize_indicator(5, 0, 10, "max") - 0.5) < 1e-9


def test_ahp_weights_sum_to_one():
    eng = AHPEngine.from_weights([0.3, 0.3, 0.05, 0.2, 0.15])
    assert abs(sum(eng.weights) - 1.0) < 1e-9
    assert eng.is_consistent          # идеально согласованная матрица


def test_matrix_aggregate_in_range():
    m = LeopoldMatrix.from_base()
    agg = m.aggregate()
    assert set(agg.keys()) == set(COMPONENTS)
    assert all(-1.0 <= v <= 1.0 for v in agg.values())


def test_matrix_roundtrip():
    m = LeopoldMatrix.from_base()
    m2 = LeopoldMatrix.from_dict(m.to_dict())
    a1, a2 = m.aggregate(), m2.aggregate()
    assert all(abs(a1[c] - a2[c]) < 1e-9 for c in COMPONENTS)


def test_interpret():
    assert "положительная" in interpret(0.8)
    assert "отрицательная" in interpret(0.2)
