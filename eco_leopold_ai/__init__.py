# -*- coding: utf-8 -*-
"""
ECO-Leopold-AI — интеллектуальный агент экологической оценки ИТ-проектов
на основе цифровой матрицы Леопольда (LLM + AHP + Random Forest + RAG).

Прототип к магистерской диссертации «Методы оценки ценности экологических
проектов». Реализует многомерную модель экологической ценности V_Env.
"""
from .domain import COMPONENTS, COMPONENT_RU, CATEGORIES
from .ahp import AHPEngine
from .leopold_matrix import LeopoldMatrix, Cell
from .venv_model import v_env, normalize_indicator, interpret
from .classifier import SensitivityClassifier
from .rag import RAGRetriever, EIACase
from .llm_preprocessor import LLMPreprocessor
from .agent import EcoLeopoldAgent, AssessmentResult

__version__ = "1.0.0"
__all__ = [
    "COMPONENTS", "COMPONENT_RU", "CATEGORIES", "AHPEngine", "LeopoldMatrix",
    "Cell", "v_env", "normalize_indicator", "interpret", "SensitivityClassifier",
    "RAGRetriever", "EIACase", "LLMPreprocessor", "EcoLeopoldAgent",
    "AssessmentResult",
]
