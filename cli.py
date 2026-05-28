#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Командный интерфейс ECO-Leopold-AI.

Примеры запуска:
    python cli.py portfolio            # оценить весь синтетический портфель
    python cli.py portfolio --figures  # дополнительно сохранить графики в out/
    python cli.py assess --json my_project.json
    python cli.py metrics              # показать метрики качества подсистем
    python cli.py --llm ollama portfolio   # использовать реальную Llama-3 через Ollama
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from eco_leopold_ai.portfolio import build_agent, load_portfolio, verified_matrix_for
from eco_leopold_ai.viz import plot_heatmap, plot_venv_bars


def cmd_portfolio(args):
    agent = build_agent(llm_backend=args.llm)
    print(agent.ahp.report())
    print()
    projects = load_portfolio()
    results = []
    for p in projects:
        res = agent.assess(p, verified_matrix=verified_matrix_for(p))
        results.append(res)
        print(res.summary())
        print()
    ranked = agent.rank(results)
    print("Ранжирование по экологической ценности:")
    for i, r in enumerate(ranked, 1):
        print(f"  {i}. {r.title:32s} V_Env = {r.v_env:.2f}")
    if args.figures:
        out = Path("out"); out.mkdir(exist_ok=True)
        for r in results:
            plot_heatmap(r.matrix, f"Матрица Леопольда — {r.title}",
                         str(out / f"heatmap_{r.project_id}.png"))
        plot_venv_bars(ranked, str(out / "venv_portfolio.png"))
        print(f"\nГрафики сохранены в каталог {out}/")


def cmd_assess(args):
    agent = build_agent(llm_backend=args.llm)
    project = json.loads(Path(args.json).read_text(encoding="utf-8"))
    res = agent.assess(project, verified_matrix=verified_matrix_for(project))
    print(res.summary())
    print("\nЖурнал прослеживаемости (audit-лог):")
    for step in res.audit:
        print("  -", step)


def cmd_metrics(args):
    from eco_leopold_ai.classifier import SensitivityClassifier
    from eco_leopold_ai.portfolio import load_rag_cases, load_eval_queries
    from eco_leopold_ai.rag import RAGRetriever
    clf = SensitivityClassifier().fit()
    retr = RAGRetriever().build(load_rag_cases())
    # контрольные запросы (не входят в индекс) для честной оценки Hit-Rate@3
    queries = load_eval_queries()
    hr = retr.hit_rate_at_k(queries, k=3)
    print("Метрики качества подсистем ECO-Leopold-AI:")
    print(f"  RF-Classifier  macro-F1            = {clf.macro_f1:.2f}  (бэкенд: {clf.backend})")
    print(f"  RAG-Retriever  Hit-Rate@3          = {hr:.2f}  (бэкенд: {retr.backend})")


def main():
    parser = argparse.ArgumentParser(description="ECO-Leopold-AI — агент экологической оценки ИТ-проектов")
    parser.add_argument("--llm", choices=["offline", "ollama"], default="offline",
                        help="бэкенд LLM-препроцессора (по умолчанию offline)")
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("portfolio", help="оценить синтетический портфель проектов")
    p1.add_argument("--figures", action="store_true", help="сохранить графики в out/")
    p1.set_defaults(func=cmd_portfolio)

    p2 = sub.add_parser("assess", help="оценить проект из JSON-файла")
    p2.add_argument("--json", required=True, help="путь к JSON-файлу проекта")
    p2.set_defaults(func=cmd_assess)

    p3 = sub.add_parser("metrics", help="показать метрики качества подсистем")
    p3.set_defaults(func=cmd_metrics)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
