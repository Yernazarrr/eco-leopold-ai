# -*- coding: utf-8 -*-
"""
Пример: воспроизведение апробации на синтетическом портфеле (раздел 3).

Скрипт оценивает три проекта портфеля, выводит V_Env и сравнивает их с
эталонными значениями из таблицы 3.4 диссертации, после чего сохраняет
тепловые карты матриц и диаграмму V_Env в каталог out/.

Запуск из корня репозитория:  python examples/run_portfolio.py
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eco_leopold_ai.portfolio import build_agent, load_portfolio, verified_matrix_for
from eco_leopold_ai.viz import plot_heatmap, plot_venv_bars


def main():
    agent = build_agent(llm_backend="offline")
    print(agent.ahp.report(), "\n")

    projects = load_portfolio()
    results = []
    print(f"{'Проект':32s} {'V_Env (модель)':>15s} {'V_Env (Табл. 3.4)':>18s}")
    for p in projects:
        res = agent.assess(p, verified_matrix=verified_matrix_for(p))
        results.append(res)
        print(f"{res.title:32s} {res.v_env:>15.2f} {p['ref_v_env']:>18.2f}")

    out = Path("out"); out.mkdir(exist_ok=True)
    for r in results:
        plot_heatmap(r.matrix, f"Матрица Леопольда — {r.title}",
                     str(out / f"heatmap_{r.project_id}.png"))
    plot_venv_bars(agent.rank(results), str(out / "venv_portfolio.png"))
    print(f"\nГрафики сохранены в {out}/")


if __name__ == "__main__":
    main()
