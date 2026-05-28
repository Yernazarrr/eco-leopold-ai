# -*- coding: utf-8 -*-
"""Интеграционные тесты агента и воспроизводимости портфеля (pytest)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eco_leopold_ai.portfolio import (build_agent, load_portfolio,
                                      verified_matrix_for, load_rag_cases,
                                      load_eval_queries)
from eco_leopold_ai.rag import RAGRetriever


def test_portfolio_ranking():
    """Ранжирование портфеля совпадает с диссертацией: P3 > P1 > P2."""
    agent = build_agent(llm_backend="offline")
    results = [agent.assess(p, verified_matrix=verified_matrix_for(p))
               for p in load_portfolio()]
    ranked = agent.rank(results)
    assert [r.project_id for r in ranked] == ["P3", "P1", "P2"]


def test_venv_close_to_reference():
    """V_Env модели отклоняется от таблицы 3.4 не более чем на 0,02."""
    agent = build_agent(llm_backend="offline")
    for p in load_portfolio():
        res = agent.assess(p, verified_matrix=verified_matrix_for(p))
        assert abs(res.v_env - p["ref_v_env"]) <= 0.02, p["id"]


def test_hit_rate_at_3():
    retr = RAGRetriever().build(load_rag_cases())
    hr = retr.hit_rate_at_k(load_eval_queries(), k=3)
    assert hr >= 0.80


def test_audit_log_present():
    agent = build_agent(llm_backend="offline")
    p = load_portfolio()[0]
    res = agent.assess(p, verified_matrix=verified_matrix_for(p))
    assert len(res.audit) >= 4        # все этапы каскада зафиксированы
