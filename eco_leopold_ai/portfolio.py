# -*- coding: utf-8 -*-
"""
Загрузка данных и сборка агента ECO-Leopold-AI.

Читает из каталога data/:
  * ahp_reference.json — матрица попарных сравнений компонентов (AHP);
  * rag_cases.json     — база знаний EIA-кейсов для RAG;
  * portfolio.json     — синтетический портфель проектов (таблица 3.3)
                         и проверенные экспертом матрицы (для апробации).
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple
import json
import numpy as np

from .ahp import AHPEngine
from .classifier import SensitivityClassifier
from .rag import RAGRetriever, EIACase
from .llm_preprocessor import LLMPreprocessor
from .leopold_matrix import LeopoldMatrix
from .agent import EcoLeopoldAgent

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_ahp(data_dir: Path = DATA_DIR) -> AHPEngine:
    obj = json.loads((data_dir / "ahp_reference.json").read_text(encoding="utf-8"))
    return AHPEngine(np.array(obj["matrix"], dtype=float), labels=obj["labels"])


def load_rag_cases(data_dir: Path = DATA_DIR) -> List[EIACase]:
    obj = json.loads((data_dir / "rag_cases.json").read_text(encoding="utf-8"))
    return [EIACase(**c) for c in obj["cases"]]


def load_eval_queries(data_dir: Path = DATA_DIR) -> List[Tuple[str, str]]:
    """Контрольные запросы (описание, истинный домен) для оценки Hit-Rate@k."""
    obj = json.loads((data_dir / "rag_cases.json").read_text(encoding="utf-8"))
    return [tuple(q) for q in obj.get("eval_queries", [])]


def load_portfolio(data_dir: Path = DATA_DIR) -> List[Dict]:
    obj = json.loads((data_dir / "portfolio.json").read_text(encoding="utf-8"))
    return obj["projects"]


def build_agent(data_dir: Path = DATA_DIR, llm_backend: str = "offline",
                train_classifier: bool = True) -> EcoLeopoldAgent:
    """Собрать полностью настроенного агента."""
    ahp = load_ahp(data_dir)
    classifier = SensitivityClassifier().fit() if train_classifier else None
    retriever = RAGRetriever().build(load_rag_cases(data_dir))
    preprocessor = LLMPreprocessor(backend=llm_backend)
    return EcoLeopoldAgent(ahp, classifier, retriever, preprocessor)


def verified_matrix_for(project: Dict) -> LeopoldMatrix | None:
    """Вернуть проверенную матрицу проекта, если она задана в портфеле."""
    if "matrix" in project and project["matrix"]:
        return LeopoldMatrix.from_dict(project["matrix"])
    return None
