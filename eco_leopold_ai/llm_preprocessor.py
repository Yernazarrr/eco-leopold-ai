# -*- coding: utf-8 -*-
"""
LLM-Preprocessor — предзаполнение ячеек матрицы Леопольда.

Для каждого проекта препроцессор оценивает величину M, значимость I и знак
воздействия по 40 ячейкам матрицы 5 x 8, опираясь на профиль проекта и
найденные RAG-аналоги, а также выставляет уверенность по каждой ячейке.

Два режима работы:
  * offline (по умолчанию) — детерминированный эмулятор на правилах поверх
    эталонного шаблона матрицы; не требует GPU и интернета, поэтому демонстрация
    на защите воспроизводима и не зависит от внешних сервисов;
  * ollama — реальная модель Llama-3 через локальный сервер Ollama
    (если он запущен); при недоступности автоматически используется offline.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import json
import numpy as np

from .domain import COMPONENTS, CATEGORY_CODES, BASE_MATRIX
from .leopold_matrix import LeopoldMatrix, Cell


def _clip(v: float, lo: float = 1.0, hi: float = 10.0) -> float:
    return float(min(hi, max(lo, v)))


@dataclass
class LLMPreprocessor:
    """Предзаполнение матрицы Леопольда (offline-эмулятор или Ollama)."""
    backend: str = "offline"            # "offline" | "ollama"
    model: str = "llama3:8b"
    seed: int = 7

    # ---- публичный интерфейс ----------------------------------------------
    def fill_matrix(self, profile: Dict, analogues: List[str] | None = None
                    ) -> LeopoldMatrix:
        """Заполнить матрицу 5 x 8 для проекта; вернуть LeopoldMatrix."""
        if self.backend == "ollama":
            mat = self._fill_with_ollama(profile, analogues or [])
            if mat is not None:
                return mat
        return self._fill_offline(profile)

    # ---- offline-эмулятор --------------------------------------------------
    def _fill_offline(self, profile: Dict) -> LeopoldMatrix:
        """Детерминированно скорректировать эталонный шаблон под профиль проекта."""
        rng = np.random.default_rng(self.seed + int(profile.get("seed", 0)))
        dc = float(profile.get("has_datacenter", 0))         # дата-центр усиливает K1,K2,K3
        sensors = float(profile.get("has_field_sensors", 0)) # датчики усиливают K7
        substitution = float(profile.get("substitution", 0)) # замещение процессов — K6
        monitoring = float(profile.get("monitoring_index", 0)) / 10.0
        water = float(profile.get("water_use_index", 0)) / 10.0

        cells: Dict[str, Dict[str, Cell]] = {c: {} for c in COMPONENTS}
        for kcode, row in BASE_MATRIX.items():
            for ci, comp in enumerate(COMPONENTS):
                M0, I0, sign = row[ci]
                M, I = float(M0), float(I0)
                # корректировки величины воздействия по профилю проекта
                if kcode in ("K1", "K2") and dc:
                    M += 1.5 * dc
                if kcode == "K3" and dc:
                    M += 1.0 * dc
                if kcode == "K7":
                    M += 2.0 * sensors + 1.5 * monitoring
                if kcode == "K6":
                    M += 2.0 * substitution
                if kcode == "K2" and comp == "hydrosphere":
                    M += 2.0 * water
                # небольшой экспертный шум (имитация суждения модели)
                M = _clip(M + rng.normal(0, 0.3))
                I = _clip(I + rng.normal(0, 0.2))
                conf = float(np.clip(0.78 + rng.normal(0, 0.07), 0.5, 0.99))
                cells[comp][kcode] = Cell(M, I, int(sign), conf)
        return LeopoldMatrix(cells)

    # ---- интеграция с Ollama ----------------------------------------------
    def _fill_with_ollama(self, profile: Dict, analogues: List[str]):
        """Запросить Llama-3 через Ollama; вернуть LeopoldMatrix или None."""
        try:
            import requests
        except Exception:               # pragma: no cover
            return None
        prompt = self._build_prompt(profile, analogues)
        try:
            resp = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False,
                      "format": "json", "options": {"temperature": 0.2}},
                timeout=120,
            )
            resp.raise_for_status()
            data = json.loads(resp.json()["response"])
            return self._parse_llm_json(data)
        except Exception:               # pragma: no cover — недоступен Ollama
            return None

    def _build_prompt(self, profile: Dict, analogues: List[str]) -> str:
        comps = ", ".join(COMPONENTS)
        cats = ", ".join(CATEGORY_CODES)
        ctx = "\n".join(f"- {a}" for a in analogues) if analogues else "нет"
        return (
            "Ты — эксперт по оценке воздействия ИТ-проектов на окружающую среду. "
            "Заполни матрицу Леопольда. Для каждой пары (компонент, категория) "
            "укажи M (1..10), I (1..10) и sign (-1, 0, +1).\n"
            f"Компоненты: {comps}\nКатегории: {cats}\n"
            f"Профиль проекта: {json.dumps(profile, ensure_ascii=False)}\n"
            f"Похожие кейсы:\n{ctx}\n"
            "Ответ строго в JSON вида {\"atmosphere\": {\"K1\": [M, I, sign], ...}, ...}."
        )

    def _parse_llm_json(self, data: Dict):
        cells: Dict[str, Dict[str, Cell]] = {c: {} for c in COMPONENTS}
        for comp in COMPONENTS:
            for kcode in CATEGORY_CODES:
                M, I, sign = data[comp][kcode]
                cells[comp][kcode] = Cell(_clip(M), _clip(I), int(np.sign(sign)), 0.85)
        return LeopoldMatrix(cells)
