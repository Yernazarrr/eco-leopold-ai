# -*- coding: utf-8 -*-
"""
Визуализация результатов: тепловая карта матрицы Леопольда и график V_Env.

Используется matplotlib. Подписи — полные, без сокращений.
"""
from __future__ import annotations
from typing import Dict, List
import numpy as np

from .domain import COMPONENTS, COMPONENT_RU, CATEGORIES
from .leopold_matrix import LeopoldMatrix


def _lazy_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_heatmap(matrix: LeopoldMatrix, title: str, path: str) -> str:
    """Сохранить тепловую карту матрицы Леопольда (строки K1..K8, столбцы — компоненты)."""
    plt = _lazy_plt()
    arr = matrix.heatmap_array()
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    im = ax.imshow(arr, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(COMPONENTS)))
    ax.set_xticklabels([COMPONENT_RU[c] for c in COMPONENTS], rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(len(CATEGORIES)))
    ax.set_yticklabels([f"{c.code} {c.name_ru}" for c in CATEGORIES], fontsize=8)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, f"{arr[i, j]:+.2f}", ha="center", va="center", fontsize=7,
                    color="black")
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("Знаковое воздействие (sign · M · I / 100)", fontsize=8)
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_venv_bars(results, path: str) -> str:
    """Сохранить столбчатую диаграмму V_Env по проектам портфеля."""
    plt = _lazy_plt()
    titles = [r.title for r in results]
    values = [r.v_env for r in results]
    colors = ["#2e7d32" if v >= 0.5 else "#c62828" for v in values]
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    bars = ax.bar(range(len(values)), values, color=colors)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Нейтральный уровень 0,5")
    ax.set_xticks(range(len(titles)))
    ax.set_xticklabels(titles, rotation=12, ha="right", fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("V_Env")
    ax.set_title("Интегральная экологическая ценность проектов портфеля", fontsize=11)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
