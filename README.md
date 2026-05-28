# ECO-Leopold-AI

**Интеллектуальный агент экологической оценки ИТ-проектов на основе цифровой матрицы Леопольда**
*(LLM + AHP + Random Forest + RAG)*

Прототип к магистерской диссертации **«Методы оценки ценности экологических проектов»**.
Агент реализует многомерную модель экологической ценности **V_Env** и автоматизирует
заполнение матрицы Леопольда 5 × 8 для ИТ-проектов.

---

## Что делает агент

Для каждого проекта агент проходит каскад этапов (рисунок 3.1 диссертации):

1. **RF-Classifier** — относит проект к одному из четырёх классов экологической чувствительности (I–IV);
2. **RAG-Retriever** — находит похожие ранее оценённые EIA-кейсы в базе знаний;
3. **LLM-Preprocessor** — предзаполняет 40 ячеек матрицы Леопольда (величина M, значимость I, знак) с оценкой уверенности;
4. **экспертная верификация** — при наличии используется проверенная экспертом матрица;
5. **агрегирование** — вычисляет воздействия `A_c` по пяти компонентам среды;
6. **AHP-Engine** — определяет веса компонентов `w_c` методом анализа иерархий (с контролем согласованности CR);
7. **V_Env** — рассчитывает итоговый показатель экологической ценности.

Все шаги фиксируются в журнале прослеживаемости (audit-лог).

### Модель экологической ценности

```
V_Env = 0,5 · (1 + Σ_c w_c · A_c),   Σ_c w_c = 1,   A_c ∈ [−1; +1]
```

Значение в диапазоне `[0; 1]`: выше 0,5 — экологически положительный проект, ниже — отрицательный.

---

## Установка

```bash
git clone https://github.com/<your-account>/eco-leopold-ai.git
cd eco-leopold-ai
pip install -r requirements.txt
python build_data.py          # сгенерировать файлы данных (data/*.json)
```

Зависимости минимальны: `numpy`, `scikit-learn`, `matplotlib`. Библиотеки
`faiss-cpu`, `sentence-transformers` и `requests` опциональны — без них
прототип запускается в офлайн-режиме (важно для воспроизводимой демонстрации).

---

## Демонстрация

Тепловая карта матрицы Леопольда (проект «AI Precision Agriculture»):

![Heatmap P3](docs/heatmap_P3.png)

Интегральная экологическая ценность V_Env по портфелю:

![V_Env portfolio](docs/venv_portfolio.png)

---

## Запуск

```bash
# оценить весь синтетический портфель (P1–P3) и вывести ранжирование
python cli.py portfolio

# то же + сохранить тепловые карты и диаграмму V_Env в каталог out/
python cli.py portfolio --figures

# показать метрики качества подсистем
python cli.py metrics

# оценить произвольный проект из JSON-файла
python cli.py assess --json examples/my_project.json

# использовать реальную модель Llama-3 через локальный Ollama
python cli.py --llm ollama portfolio
```

### Воспроизведение результатов диссертации

```bash
python examples/run_portfolio.py
```

| Проект | V_Env (модель) | V_Env (Табл. 3.4) |
|--------|:--------------:|:-----------------:|
| AI Precision Agriculture     | 0.80 | 0.81 |
| Smart Air Quality Monitoring | 0.73 | 0.74 |
| Green Data Center retrofit   | 0.68 | 0.68 |

Ранжирование по экологической ценности **P3 > P1 > P2** совпадает с диссертацией.

Метрики качества подсистем (`python cli.py metrics`):

| Подсистема | Метрика | Достигнуто |
|------------|---------|:----------:|
| RF-Classifier | macro-F1 | 0.77 |
| RAG-Retriever | Hit-Rate@3 | 0.87 |
| AHP-Engine | отношение согласованности CR | 0.00 (≤ 0,10) |

---

## Режим реальной LLM (Ollama)

```bash
# установить Ollama (https://ollama.com) и загрузить модель
ollama pull llama3:8b
# запустить агента с реальной моделью
python cli.py --llm ollama portfolio
```

При недоступности Ollama агент автоматически переключается на офлайн-эмулятор.

---

## Структура проекта

```
eco-leopold-ai/
├── eco_leopold_ai/
│   ├── domain.py            # компоненты, категории, базовая матрица (Табл. 2.1–2.3)
│   ├── leopold_matrix.py    # цифровая матрица 5×8 и агрегирование A_c
│   ├── venv_model.py        # нормирование и V_Env (формулы 2.1–2.3)
│   ├── ahp.py               # AHP-веса и контроль согласованности (формула 2.5)
│   ├── classifier.py        # Random Forest классификатор чувствительности
│   ├── rag.py               # поиск аналогов (FAISS / numpy)
│   ├── llm_preprocessor.py  # предзаполнение матрицы (offline / Ollama)
│   ├── agent.py             # каскадный оркестратор
│   ├── portfolio.py         # загрузка данных и сборка агента
│   └── viz.py               # тепловая карта и диаграмма V_Env
├── data/                    # AHP-матрица, портфель, база RAG-кейсов
├── examples/run_portfolio.py
├── tests/                   # pytest
├── build_data.py            # генерация данных
└── cli.py                   # командный интерфейс
```

---

## Тесты

```bash
pip install pytest
pytest -q
```

---

## English summary

**ECO-Leopold-AI** is an AI agent for the environmental assessment of IT projects,
built around a digital 5 × 8 Leopold matrix and the multidimensional environmental
value model **V_Env**. It chains a Random Forest sensitivity classifier, a RAG
retriever over an EIA case base, an LLM preprocessor (offline emulator with an
optional Ollama / Llama-3 backend) that pre-fills the matrix, AHP-based component
weighting with a consistency check, and the final V_Env computation. The prototype
runs fully offline for reproducible demonstrations. It accompanies the master's
thesis *"Methods for assessing the value of ecological projects"*.

```bash
pip install -r requirements.txt && python build_data.py && python cli.py portfolio
```

---

## Цитирование

Если вы используете этот код, сошлитесь на магистерскую диссертацию:
Мукаметали Е. «Методы оценки ценности экологических проектов». 2026.

## Лицензия

MIT — см. файл [LICENSE](LICENSE).

> **Примечание.** Синтетический портфель проектов и метрики качества получены в
> контролируемом вычислительном эксперименте и предназначены для апробации
> прототипа. Источники исходных параметров приведены в справке «Источники данных
> диссертации».
