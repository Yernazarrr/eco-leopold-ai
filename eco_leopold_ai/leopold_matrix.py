# -*- coding: utf-8 -*-
"""
Цифровая матрица Леопольда 5 x 8.

Каждая ячейка (компонент c, категория k) описывается тройкой
(M, I, sign): величина воздействия M в диапазоне 1..10, значимость I
в диапазоне 1..10 и знак воздействия sign из {-1, 0, +1}.

Агрегированное воздействие на компонент c вычисляется как
взвешенное по значимости среднее знаков (диапазон [-1; +1]):

    A_c = sum_k ( sign_ck * M_ck * I_ck ) / sum_k ( M_ck * I_ck )

То есть A_c равно +1, если все значимые воздействия на компонент
положительны, и -1, если все отрицательны.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List
import numpy as np

from .domain import COMPONENTS, CATEGORY_CODES, BASE_MATRIX


@dataclass
class Cell:
    M: float          # величина воздействия 1..10
    I: float          # значимость 1..10
    sign: int         # -1, 0, +1
    confidence: float = 1.0   # уверенность агента/эксперта по ячейке (0..1)

    @property
    def signed_weight(self) -> float:
        """Знаковый вклад ячейки: sign * M * I."""
        return self.sign * self.M * self.I

    @property
    def magnitude(self) -> float:
        """Модуль вклада ячейки: |M * I| (ноль, если знак нейтральный)."""
        return abs(self.M * self.I) if self.sign != 0 else 0.0


class LeopoldMatrix:
    """Цифровая матрица Леопольда 5 x 8 для одного проекта."""

    def __init__(self, cells: Dict[str, Dict[str, Cell]]):
        # cells[component][category_code] = Cell
        self.cells = cells

    # ---- конструкторы ------------------------------------------------------
    @classmethod
    def from_base(cls) -> "LeopoldMatrix":
        """Построить матрицу из эталонного шаблона (таблица 2.3)."""
        cells: Dict[str, Dict[str, Cell]] = {c: {} for c in COMPONENTS}
        for kcode, row in BASE_MATRIX.items():
            for ci, comp in enumerate(COMPONENTS):
                M, I, sign = row[ci]
                cells[comp][kcode] = Cell(float(M), float(I), int(sign))
        return cls(cells)

    @classmethod
    def from_dict(cls, data: Dict) -> "LeopoldMatrix":
        """Восстановить матрицу из сериализованного словаря."""
        cells: Dict[str, Dict[str, Cell]] = {c: {} for c in COMPONENTS}
        for comp in COMPONENTS:
            for kcode in CATEGORY_CODES:
                M, I, sign, *rest = data[comp][kcode]
                conf = rest[0] if rest else 1.0
                cells[comp][kcode] = Cell(float(M), float(I), int(sign), float(conf))
        return cls(cells)

    def to_dict(self) -> Dict:
        return {comp: {k: [c.M, c.I, c.sign, c.confidence]
                       for k, c in self.cells[comp].items()}
                for comp in COMPONENTS}

    # ---- агрегирование -----------------------------------------------------
    def aggregate(self) -> Dict[str, float]:
        """Вернуть агрегированные воздействия A_c по каждому компоненту."""
        out: Dict[str, float] = {}
        for comp in COMPONENTS:
            signed = sum(self.cells[comp][k].signed_weight for k in CATEGORY_CODES)
            total = sum(self.cells[comp][k].magnitude for k in CATEGORY_CODES)
            out[comp] = float(np.clip(signed / total, -1.0, 1.0)) if total > 0 else 0.0
        return out

    def mean_confidence(self) -> float:
        """Средняя уверенность по всем значимым ячейкам (для «карты согласия»)."""
        vals = [self.cells[c][k].confidence
                for c in COMPONENTS for k in CATEGORY_CODES
                if self.cells[c][k].sign != 0]
        return float(np.mean(vals)) if vals else 1.0

    def heatmap_array(self) -> np.ndarray:
        """Матрица знаковых воздействий sign*M*I/100 в [-1;1] (строки K, столбцы C)."""
        arr = np.zeros((len(CATEGORY_CODES), len(COMPONENTS)))
        for ri, k in enumerate(CATEGORY_CODES):
            for cj, comp in enumerate(COMPONENTS):
                cell = self.cells[comp][k]
                arr[ri, cj] = cell.sign * cell.M * cell.I / 100.0
        return arr

    def confidence_array(self) -> np.ndarray:
        """Матрица уверенности (карта согласия) — строки K, столбцы C."""
        arr = np.ones((len(CATEGORY_CODES), len(COMPONENTS)))
        for ri, k in enumerate(CATEGORY_CODES):
            for cj, comp in enumerate(COMPONENTS):
                arr[ri, cj] = self.cells[comp][k].confidence
        return arr
