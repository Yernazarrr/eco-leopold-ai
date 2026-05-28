# -*- coding: utf-8 -*-
"""
AHP-Engine — определение весов компонентов окружающей среды
методом анализа иерархий (Analytic Hierarchy Process, T. Saaty).

Веса w_c получаются как нормированный главный собственный вектор
матрицы попарных сравнений. Согласованность суждений контролируется
отношением согласованности CR = CI / RI (формула 2.5 диссертации),
где CI = (lambda_max - n) / (n - 1). Допустимо CR <= 0,10.
"""
from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np

from .domain import COMPONENTS

# Индекс случайной согласованности (Random Index) по Саати, для n = 1..10.
RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12,
                6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def priority_weights(matrix: np.ndarray) -> np.ndarray:
    """Главный собственный вектор матрицы попарных сравнений (нормированный)."""
    values, vectors = np.linalg.eig(matrix)
    k = int(np.argmax(values.real))
    w = np.abs(vectors[:, k].real)
    return w / w.sum()


def consistency_ratio(matrix: np.ndarray) -> Tuple[float, float, float]:
    """Вернуть (lambda_max, CI, CR) для матрицы попарных сравнений."""
    n = matrix.shape[0]
    values = np.linalg.eigvals(matrix)
    lam_max = float(values.real.max())
    ci = (lam_max - n) / (n - 1) if n > 1 else 0.0
    ri = RANDOM_INDEX.get(n, 1.49)
    cr = ci / ri if ri > 0 else 0.0
    return lam_max, ci, cr


class AHPEngine:
    """Обёртка над матрицей попарных сравнений компонентов среды."""

    def __init__(self, matrix: np.ndarray, labels: List[str] | None = None):
        matrix = np.asarray(matrix, dtype=float)
        assert matrix.shape[0] == matrix.shape[1], "матрица должна быть квадратной"
        self.matrix = matrix
        self.labels = labels or list(COMPONENTS)
        self.weights = priority_weights(matrix)
        self.lambda_max, self.ci, self.cr = consistency_ratio(matrix)

    @property
    def is_consistent(self) -> bool:
        """True, если отношение согласованности не превышает 0,10."""
        return self.cr <= 0.10

    def weights_dict(self) -> Dict[str, float]:
        return {lab: float(w) for lab, w in zip(self.labels, self.weights)}

    def report(self) -> str:
        lines = ["AHP-веса компонентов окружающей среды:"]
        for lab, w in self.weights_dict().items():
            lines.append(f"  {lab:16s}: {w:.4f}")
        flag = "согласована" if self.is_consistent else "НЕ согласована"
        lines.append(f"  lambda_max = {self.lambda_max:.4f}, CI = {self.ci:.4f}, "
                     f"CR = {self.cr:.4f} ({flag})")
        return "\n".join(lines)

    @classmethod
    def from_weights(cls, weights: List[float], labels: List[str] | None = None) -> "AHPEngine":
        """Построить идеально согласованную матрицу a_ij = w_i / w_j из весов."""
        w = np.asarray(weights, dtype=float)
        w = w / w.sum()
        matrix = np.outer(w, 1.0 / w)
        return cls(matrix, labels)
