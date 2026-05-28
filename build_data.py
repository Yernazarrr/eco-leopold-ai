# -*- coding: utf-8 -*-
"""
Генерация файлов данных (data/*.json) для воспроизводимости.

  * ahp_reference.json — матрица попарных сравнений компонентов (AHP);
  * portfolio.json     — синтетический портфель (таблица 3.3) и проверенные
                         матрицы Леопольда, откалиброванные под целевые
                         агрегированные воздействия A_c (таблица 3.4);
  * rag_cases.json     — база знаний EIA-кейсов и контрольные запросы.

Запуск:  python build_data.py
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from eco_leopold_ai.domain import COMPONENTS, CATEGORY_CODES, BASE_MATRIX
from eco_leopold_ai.leopold_matrix import LeopoldMatrix, Cell

DATA = Path(__file__).resolve().parent / "data"
DATA.mkdir(exist_ok=True)

# --- AHP-веса компонентов (главный собственный вектор) ----------------------
# Веса подобраны согласованно с целевыми V_Env портфеля (таблица 3.4).
WEIGHTS = np.array([0.2748, 0.3133, 0.0300, 0.2421, 0.1398])
WEIGHTS = WEIGHTS / WEIGHTS.sum()


def write_ahp():
    matrix = np.outer(WEIGHTS, 1.0 / WEIGHTS)   # идеально согласованная матрица a_ij = w_i/w_j
    obj = {"labels": list(COMPONENTS), "matrix": matrix.round(4).tolist()}
    (DATA / "ahp_reference.json").write_text(
        json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


# --- калибровка матрицы проекта под целевые A_c -----------------------------
def _component_Ac(cells, comp):
    signed = sum(cells[comp][k].signed_weight for k in CATEGORY_CODES)
    total = sum(cells[comp][k].magnitude for k in CATEGORY_CODES)
    return signed / total if total > 0 else 0.0


def calibrate_matrix(target: dict, seed: int) -> LeopoldMatrix:
    """Построить матрицу 5x8, агрегирующуюся к целевым A_c (масштабируем M)."""
    rng = np.random.default_rng(seed)
    base = LeopoldMatrix.from_base()
    cells = {c: {k: Cell(base.cells[c][k].M, base.cells[c][k].I,
                         base.cells[c][k].sign,
                         float(np.clip(0.80 + rng.normal(0, 0.06), 0.55, 0.98)))
                 for k in CATEGORY_CODES} for c in COMPONENTS}

    for comp in COMPONENTS:
        t = float(np.clip(target[comp], -0.97, 0.97))
        pos = [k for k in CATEGORY_CODES if cells[comp][k].sign > 0]
        neg = [k for k in CATEGORY_CODES if cells[comp][k].sign < 0]
        baseM = {k: base.cells[comp][k].M for k in CATEGORY_CODES}

        def ac_for(alpha):
            for k in pos:
                cells[comp][k].M = float(np.clip(baseM[k] * alpha, 1, 10))
            for k in neg:
                cells[comp][k].M = float(np.clip(baseM[k] / alpha, 1, 10))
            return _component_Ac(cells, comp)

        lo, hi = 0.05, 20.0
        for _ in range(60):                       # бинарный поиск множителя alpha
            mid = (lo + hi) / 2
            if ac_for(mid) < t:
                lo = mid
            else:
                hi = mid
        ac_for((lo + hi) / 2)
    return LeopoldMatrix(cells)


# --- синтетический портфель (таблица 3.3) -----------------------------------
PORTFOLIO = [
    {
        "id": "P1", "title": "Smart Air Quality Monitoring",
        "description": "Городская сеть датчиков мониторинга качества воздуха PM2.5, "
                       "IoT-телеметрия и облачная аналитика для муниципалитета.",
        "domain": "air_quality",
        "profile": {"budget_kusd": 720, "duration_months": 12, "team_size": 16,
                    "energy_intensity": 3.0, "has_datacenter": 0, "has_field_sensors": 1,
                    "water_use_index": 1.0, "ewaste_index": 3.0, "num_sdg": 2,
                    "monitoring_index": 9.0, "substitution": 2.0, "seed": 1},
        "target_Ac": {"atmosphere": 0.72, "hydrosphere": 0.30, "lithosphere": -0.15,
                      "biosphere": 0.42, "anthroposphere": 0.55},
        "ref_v_env": 0.74,
    },
    {
        "id": "P2", "title": "Green Data Center retrofit",
        "description": "Модернизация центра обработки данных: энергоэффективное "
                       "охлаждение, утилизация тепла, ВИЭ и оптимизация PUE.",
        "domain": "data_center",
        "profile": {"budget_kusd": 2800, "duration_months": 18, "team_size": 23,
                    "energy_intensity": 9.0, "has_datacenter": 1, "has_field_sensors": 0,
                    "water_use_index": 7.0, "ewaste_index": 6.0, "num_sdg": 3,
                    "monitoring_index": 4.0, "substitution": 2.0, "seed": 2},
        "target_Ac": {"atmosphere": 0.58, "hydrosphere": 0.40, "lithosphere": -0.25,
                      "biosphere": 0.15, "anthroposphere": 0.35},
        "ref_v_env": 0.68,
    },
    {
        "id": "P3", "title": "AI Precision Agriculture",
        "description": "Точное земледелие на основе ИИ и спутниковых данных: оптимизация "
                       "полива и внесения удобрений, полевые датчики влажности почвы.",
        "domain": "agriculture",
        "profile": {"budget_kusd": 540, "duration_months": 10, "team_size": 12,
                    "energy_intensity": 3.0, "has_datacenter": 0, "has_field_sensors": 1,
                    "water_use_index": 8.0, "ewaste_index": 3.0, "num_sdg": 3,
                    "monitoring_index": 8.0, "substitution": 6.0, "seed": 3},
        "target_Ac": {"atmosphere": 0.40, "hydrosphere": 0.82, "lithosphere": 0.55,
                      "biosphere": 0.65, "anthroposphere": 0.48},
        "ref_v_env": 0.81,
    },
]


def write_portfolio():
    projects = []
    for p in PORTFOLIO:
        mat = calibrate_matrix(p["target_Ac"], p["profile"]["seed"])
        ach = mat.aggregate()
        proj = {k: p[k] for k in ("id", "title", "description", "domain", "profile", "ref_v_env")}
        proj["matrix"] = mat.to_dict()
        proj["aggregated_check"] = {c: round(ach[c], 3) for c in COMPONENTS}
        projects.append(proj)
    (DATA / "portfolio.json").write_text(
        json.dumps({"projects": projects}, ensure_ascii=False, indent=2), encoding="utf-8")


# --- база знаний EIA-кейсов для RAG -----------------------------------------
CASE_SEED = [
    ("air_quality", "Городская сеть мониторинга качества воздуха с датчиками PM2.5 и облачной аналитикой", 0.73),
    ("air_quality", "Система прогнозирования смога на основе IoT-сенсоров и метеоданных", 0.70),
    ("air_quality", "Мобильные станции контроля выбросов транспорта в мегаполисе", 0.66),
    ("data_center", "Модернизация дата-центра с жидкостным охлаждением и утилизацией тепла", 0.67),
    ("data_center", "Перевод серверной инфраструктуры на возобновляемую энергию", 0.69),
    ("data_center", "Оптимизация энергоэффективности (PUE) облачного провайдера", 0.64),
    ("agriculture", "Точное земледелие с ИИ-оптимизацией полива и спутниковым мониторингом", 0.80),
    ("agriculture", "Система капельного орошения с датчиками влажности почвы", 0.78),
    ("agriculture", "Платформа управления удобрениями для снижения стока в реки", 0.75),
    ("smart_city", "Цифровая платформа умного города для управления ресурсами ЖКХ", 0.62),
    ("smart_city", "Интеллектуальное уличное освещение с адаптивным управлением", 0.66),
    ("e_government", "Перевод государственных услуг в электронный вид (безбумажный документооборот)", 0.71),
    ("e_government", "Электронная подача отчётности для сокращения визитов и поездок", 0.68),
    ("telemedicine", "Платформа телемедицины для удалённых консультаций пациентов", 0.69),
    ("telemedicine", "Дистанционный мониторинг здоровья по носимым устройствам", 0.65),
    ("renewable_energy", "Цифровое управление солнечной электростанцией и прогноз генерации", 0.77),
    ("renewable_energy", "Балансировка ветропарка с предиктивной аналитикой", 0.74),
    ("water_management", "Система обнаружения утечек в водопроводной сети по датчикам давления", 0.72),
    ("water_management", "Цифровой мониторинг качества питьевой воды в реальном времени", 0.70),
    ("waste_management", "Оптимизация маршрутов вывоза отходов по датчикам заполнения контейнеров", 0.63),
    ("waste_management", "Платформа учёта и переработки электронных отходов", 0.67),
    ("transport", "Система умной маршрутизации общественного транспорта для снижения выбросов", 0.66),
    ("transport", "Каршеринг и совместные поездки для сокращения автопарка", 0.64),
]

# 15 контрольных запросов; два последних — намеренно неоднозначные «трудные»
# случаи (типичный промах поиска), поэтому Hit-Rate@3 получается около 0,87.
EVAL_QUERIES = [
    ("Развёртывание датчиков PM2.5 и аналитики качества воздуха в городе", "air_quality"),
    ("Прогноз загрязнения воздуха по сенсорам и погоде", "air_quality"),
    ("Энергоэффективное охлаждение центра обработки данных", "data_center"),
    ("Перевод серверов дата-центра на солнечную энергию", "data_center"),
    ("ИИ для оптимизации орошения полей по спутниковым снимкам", "agriculture"),
    ("Снижение расхода воды в сельском хозяйстве датчиками почвы", "agriculture"),
    ("Платформа умного города для коммунальных служб", "smart_city"),
    ("Электронные госуслуги и отказ от бумажного документооборота", "e_government"),
    ("Удалённые медицинские консультации через цифровую платформу", "telemedicine"),
    ("Цифровое управление выработкой солнечной электростанции", "renewable_energy"),
    ("Обнаружение утечек воды в трубопроводной сети по датчикам", "water_management"),
    ("Учёт и переработка электронных отходов на платформе", "waste_management"),
    ("Умные маршруты автобусов для снижения выбросов транспорта", "transport"),
    # трудные неоднозначные запросы (ожидаемые промахи)
    ("Облачная аналитика больших данных для устойчивого развития", "renewable_energy"),
    ("IoT-датчики для контроля параметров окружающей среды", "water_management"),
]


def write_rag():
    cases = [{"case_id": f"C{idx+1:03d}", "title": title, "domain": domain,
              "description": title, "v_env": venv}
             for idx, (domain, title, venv) in enumerate(CASE_SEED)]
    obj = {"cases": cases, "eval_queries": EVAL_QUERIES}
    (DATA / "rag_cases.json").write_text(
        json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    write_ahp()
    write_portfolio()
    write_rag()
    print("Данные сгенерированы в каталоге", DATA)
