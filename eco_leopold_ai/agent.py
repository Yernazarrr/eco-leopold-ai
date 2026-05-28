# -*- coding: utf-8 -*-
"""
ECO-Leopold-AI — каскадный оркестратор интеллектуального агента.

Каскад этапов (рисунок 3.1 диссертации):
  1) RF-Classifier   — класс экологической чувствительности проекта;
  2) RAG-Retriever   — поиск похожих EIA-кейсов в базе знаний;
  3) LLM-Preprocessor — предзаполнение матрицы Леопольда 5 x 8 (M, I, знак);
  4) экспертная верификация (опционально — заранее проверенная матрица);
  5) агрегирование    — воздействия A_c по компонентам;
  6) AHP-Engine       — веса w_c компонентов;
  7) V_Env            — итоговый показатель экологической ценности.

Каждый шаг фиксируется в audit-логе для прослеживаемости результата.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np

from .ahp import AHPEngine
from .classifier import SensitivityClassifier
from .rag import RAGRetriever, EIACase
from .llm_preprocessor import LLMPreprocessor
from .leopold_matrix import LeopoldMatrix
from .venv_model import v_env, interpret
from .domain import COMPONENTS, COMPONENT_RU, SENSITIVITY_RU


@dataclass
class AssessmentResult:
    """Результат оценки одного проекта."""
    project_id: str
    title: str
    sensitivity: str
    aggregated: Dict[str, float]
    v_env: float
    matrix: LeopoldMatrix
    analogues: List[str] = field(default_factory=list)
    confidence: float = 1.0
    audit: List[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Проект: {self.title} ({self.project_id})",
            f"  Класс экологической чувствительности: {self.sensitivity} "
            f"({SENSITIVITY_RU.get(self.sensitivity, '')})",
            "  Агрегированные воздействия A_c по компонентам:",
        ]
        for c in COMPONENTS:
            lines.append(f"    {COMPONENT_RU[c]:14s}: {self.aggregated[c]:+.2f}")
        lines.append(f"  Средняя уверенность агента: {self.confidence:.2f}")
        lines.append(f"  V_Env = {self.v_env:.2f} — {interpret(self.v_env)}")
        return "\n".join(lines)


class EcoLeopoldAgent:
    """Каскадный интеллектуальный агент экологической оценки."""

    def __init__(self, ahp: AHPEngine,
                 classifier: Optional[SensitivityClassifier] = None,
                 retriever: Optional[RAGRetriever] = None,
                 preprocessor: Optional[LLMPreprocessor] = None):
        self.ahp = ahp
        self.classifier = classifier
        self.retriever = retriever
        self.preprocessor = preprocessor or LLMPreprocessor()
        self.weights = ahp.weights_dict()

    def assess(self, project: Dict,
               verified_matrix: Optional[LeopoldMatrix] = None) -> AssessmentResult:
        """Оценить проект; при наличии — использовать проверенную экспертом матрицу."""
        audit: List[str] = []
        profile = project.get("profile", {})

        # 1) классификация чувствительности
        sensitivity = "—"
        if self.classifier is not None:
            sensitivity = self.classifier.predict_class(profile)
            audit.append(f"RF-Classifier: класс чувствительности = {sensitivity}")

        # 2) поиск аналогов (RAG)
        analogues: List[str] = []
        if self.retriever is not None:
            top = self.retriever.query(project.get("description", project.get("title", "")), k=3)
            analogues = [f"{c.title} (V_Env={c.v_env:.2f}, sim={s:.2f})" for c, s in top]
            audit.append("RAG-Retriever: " + "; ".join(analogues))

        # 3) предзаполнение матрицы (или верифицированная матрица)
        if verified_matrix is not None:
            matrix = verified_matrix
            audit.append("LLM-Preprocessor: использована проверенная экспертом матрица")
        else:
            matrix = self.preprocessor.fill_matrix(profile, analogues)
            audit.append(f"LLM-Preprocessor ({self.preprocessor.backend}): "
                         f"матрица 5x8 предзаполнена")

        # 4) агрегирование A_c
        aggregated = matrix.aggregate()
        audit.append("Агрегирование: A_c = " + ", ".join(
            f"{COMPONENT_RU[c]}={aggregated[c]:+.2f}" for c in COMPONENTS))

        # 5) V_Env по AHP-весам
        value = v_env(aggregated, self.weights)
        audit.append(f"AHP-веса: {', '.join(f'{c}={self.weights[c]:.3f}' for c in COMPONENTS)}")
        audit.append(f"V_Env = {value:.3f}")

        return AssessmentResult(
            project_id=project.get("id", "—"),
            title=project.get("title", "—"),
            sensitivity=sensitivity,
            aggregated=aggregated,
            v_env=value,
            matrix=matrix,
            analogues=analogues,
            confidence=matrix.mean_confidence(),
            audit=audit,
        )

    def rank(self, results: List[AssessmentResult]) -> List[AssessmentResult]:
        """Отранжировать проекты по убыванию экологической ценности."""
        return sorted(results, key=lambda r: r.v_env, reverse=True)
