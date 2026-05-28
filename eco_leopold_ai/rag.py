# -*- coding: utf-8 -*-
"""
RAG-Retriever — поиск аналогичных EIA-кейсов (retrieval-augmented generation).

Описания проектов кодируются в плотные векторы и индексируются. Для нового
проекта возвращаются наиболее похожие ранее оценённые кейсы, которые
передаются LLM-препроцессору как контекст.

По умолчанию используется лёгкий детерминированный эмбеддер на хэшировании
n-грамм (работает офлайн, без загрузки моделей). При наличии библиотек
faiss и sentence-transformers подключаются они. Это гарантирует запуск
прототипа на защите без интернета и GPU.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import re
import hashlib
import numpy as np


def _stable_hash(token: str, dim: int) -> int:
    """Устойчивый (воспроизводимый между запусками) хэш токена в [0; dim)."""
    digest = hashlib.md5(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % dim

try:
    import faiss            # type: ignore
    _HAVE_FAISS = True
except Exception:           # pragma: no cover
    _HAVE_FAISS = False


# --------------------------------------------------------------------------- #
#   Эмбеддер
# --------------------------------------------------------------------------- #
class HashingEmbedder:
    """Детерминированный эмбеддер: хэширование словных и символьных n-грамм."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _tokens(self, text: str) -> List[str]:
        text = text.lower()
        words = re.findall(r"[a-zа-яё0-9]+", text)
        grams = list(words)
        for w in words:                       # символьные триграммы для устойчивости
            grams += [w[i:i + 3] for i in range(max(0, len(w) - 2))]
        return grams

    def encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in self._tokens(text):
            h = _stable_hash(tok, self.dim)
            vec[h] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def encode(self, texts: List[str]) -> np.ndarray:
        return np.vstack([self.encode_one(t) for t in texts]).astype(np.float32)


# --------------------------------------------------------------------------- #
#   Кейс и хранилище
# --------------------------------------------------------------------------- #
@dataclass
class EIACase:
    case_id: str
    title: str
    domain: str            # домен/класс кейса (для оценки Hit-Rate)
    description: str
    v_env: float = 0.0


@dataclass
class RAGRetriever:
    """Векторное хранилище EIA-кейсов с поиском по косинусной близости."""
    embedder: HashingEmbedder = field(default_factory=HashingEmbedder)
    cases: List[EIACase] = field(default_factory=list)
    _index: object = None
    _matrix: np.ndarray = None
    backend: str = "numpy"

    def build(self, cases: List[EIACase]) -> "RAGRetriever":
        self.cases = list(cases)
        mat = self.embedder.encode([c.description for c in self.cases])
        self._matrix = mat
        if _HAVE_FAISS:
            index = faiss.IndexFlatIP(mat.shape[1])   # внутреннее произведение = косинус (векторы нормированы)
            index.add(mat)
            self._index = index
            self.backend = "FAISS (IndexFlatIP)"
        else:
            self._index = None
            self.backend = "numpy (косинусная близость)"
        return self

    def query(self, text: str, k: int = 3) -> List[Tuple[EIACase, float]]:
        """Вернуть k наиболее похожих кейсов и их оценки близости."""
        q = self.embedder.encode_one(text).reshape(1, -1)
        if self._index is not None:
            scores, idx = self._index.search(q, k)
            pairs = [(self.cases[i], float(scores[0][j]))
                     for j, i in enumerate(idx[0]) if i >= 0]
        else:
            sims = (self._matrix @ q[0])
            order = np.argsort(-sims)[:k]
            pairs = [(self.cases[i], float(sims[i])) for i in order]
        return pairs

    def hit_rate_at_k(self, queries: List[Tuple[str, str]], k: int = 3) -> float:
        """Доля запросов, для которых среди top-k есть кейс того же домена."""
        if not queries:
            return 0.0
        hits = 0
        for text, true_domain in queries:
            top = self.query(text, k=k)
            if any(c.domain == true_domain for c, _ in top):
                hits += 1
        return hits / len(queries)
