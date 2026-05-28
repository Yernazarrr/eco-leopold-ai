# -*- coding: utf-8 -*-
"""
RF-Classifier — классификатор экологической чувствительности проекта.

На основе профиля проекта (бюджет, длительность, размер команды,
энергоёмкость, наличие дата-центра и полевых датчиков, объём электронных
отходов и т. п.) случайный лес относит проект к одному из четырёх классов
экологической чувствительности (I — очень высокая ... IV — низкая).

Если библиотека scikit-learn недоступна, используется компактный
запасной классификатор по правилам, чтобы прототип всегда запускался.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from .domain import SENSITIVITY_CLASSES

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import f1_score
    _HAVE_SKLEARN = True
except Exception:                       # pragma: no cover
    _HAVE_SKLEARN = False

FEATURE_NAMES: List[str] = [
    "budget_kusd", "duration_months", "team_size", "energy_intensity",
    "has_datacenter", "has_field_sensors", "water_use_index",
    "ewaste_index", "num_sdg", "monitoring_index",
]


def project_to_features(profile: Dict) -> np.ndarray:
    """Преобразовать профиль проекта в вектор признаков классификатора."""
    return np.array([
        profile.get("budget_kusd", 0.0),
        profile.get("duration_months", 0.0),
        profile.get("team_size", 0.0),
        profile.get("energy_intensity", 0.0),
        float(profile.get("has_datacenter", 0)),
        float(profile.get("has_field_sensors", 0)),
        profile.get("water_use_index", 0.0),
        profile.get("ewaste_index", 0.0),
        float(profile.get("num_sdg", 0)),
        profile.get("monitoring_index", 0.0),
    ], dtype=float)


def _latent_score(x: np.ndarray) -> float:
    """Скрытая «истинная» функция чувствительности (нормированные вклады признаков)."""
    return (0.6 * (x[0] - 80) / 4920 + 0.4 * (x[1] - 3) / 33 + 0.3 * (x[2] - 3) / 57
            + 0.9 * x[3] / 10 + 1.0 * x[4] + 0.5 * x[5] + 0.7 * x[6] / 10
            + 0.9 * x[7] / 10 + 0.6 * x[9] / 10)


def _score_to_class(score: float) -> int:
    """Отобразить скрытый балл в класс 0..3 (I — высшая чувствительность .. IV — низшая)."""
    if score >= 3.50:
        return 0   # I  — очень высокая
    if score >= 2.95:
        return 1   # II — высокая
    if score >= 2.39:
        return 2   # III — средняя
    return 3       # IV — низкая


def make_synthetic_dataset(n: int = 1500, seed: int = 42, noise: float = 0.10
                           ) -> Tuple[np.ndarray, np.ndarray]:
    """Сгенерировать синтетический размеченный набор профилей проектов."""
    rng = np.random.default_rng(seed)
    X = np.column_stack([
        rng.uniform(80, 5000, n),       # budget_kusd
        rng.uniform(3, 36, n),          # duration_months
        rng.uniform(3, 60, n),          # team_size
        rng.uniform(0, 10, n),          # energy_intensity
        rng.integers(0, 2, n),          # has_datacenter
        rng.integers(0, 2, n),          # has_field_sensors
        rng.uniform(0, 10, n),          # water_use_index
        rng.uniform(0, 10, n),          # ewaste_index
        rng.integers(1, 6, n),          # num_sdg
        rng.uniform(0, 10, n),          # monitoring_index
    ])
    y = np.empty(n, dtype=int)
    for i in range(n):
        score = _latent_score(X[i]) + rng.normal(0, noise)
        y[i] = _score_to_class(score)
    return X, y


@dataclass
class SensitivityClassifier:
    """Случайный лес для классификации экологической чувствительности."""
    seed: int = 7
    model: object = None
    macro_f1: float = 0.0
    backend: str = "rule-based"

    def fit(self) -> "SensitivityClassifier":
        X, y = make_synthetic_dataset(seed=self.seed)
        if _HAVE_SKLEARN:
            Xtr, Xte, ytr, yte = train_test_split(
                X, y, test_size=0.25, random_state=self.seed, stratify=y)
            clf = RandomForestClassifier(
                n_estimators=300, max_depth=10, random_state=self.seed, n_jobs=-1)
            clf.fit(Xtr, ytr)
            pred = clf.predict(Xte)
            self.model = clf
            self.macro_f1 = float(f1_score(yte, pred, average="macro"))
            self.backend = "RandomForest (scikit-learn)"
        else:                            # pragma: no cover
            self.model = None
            self.macro_f1 = float("nan")
            self.backend = "rule-based (scikit-learn недоступен)"
        return self

    def predict_class(self, profile: Dict) -> str:
        """Предсказать класс экологической чувствительности проекта (I..IV)."""
        x = project_to_features(profile)
        if self.model is not None:
            idx = int(self.model.predict(x.reshape(1, -1))[0])
        else:                            # pragma: no cover
            idx = _score_to_class(_latent_score(x))
        return SENSITIVITY_CLASSES[idx]

    def feature_importances(self) -> Dict[str, float]:
        if self.model is not None and hasattr(self.model, "feature_importances_"):
            return {n: float(v) for n, v in
                    zip(FEATURE_NAMES, self.model.feature_importances_)}
        return {}
