# ir-project-2026

Kaggle: Aleksei Tokarev.

Публичный результат на Kaggle: **0.65270 nDCG@10** (бейзлайн соревнования: 0.592).

[Слайды защиты в Google Slides](https://docs.google.com/presentation/d/1MlKVaHaAROPFiOE_FWruVGyHunLd1WyDBar0RlQoVbY/edit?usp=sharing)

## Запуск

Распакуйте [данные соревнования](https://www.kaggle.com/competitions/search-project-vk-ir-hse-fall-2026/data) в `data/`.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python solution.py data
```

Веса [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) скачиваются автоматически или берутся из `data/bge-reranker-v2-m3/`. Полный запуск до записи `submission.csv` занял **50 минут на GPU Apple M4 Pro** с 48 ГиБ объединённой памяти. Скрипт также поддерживает CUDA и CPU.

## Исследования

```bash
uv pip install catboost
python prepare_data.py data
```

Валидация: 2 909 запросов, 20% обучающей выборки, seed 42. В первом ноутбуке на 11 634 обучающих запросах перебираем 81 комбинацию около параметров ДЗ2. Выбранные параметры: `k1=1.15`, `b_title=b_body=0.625`, вес заголовка `2.6`. Они используются во всех экспериментах и в `solution.py`.

| Эксперимент | nDCG@10 | Комментарий |
|---|---:|---|
| [BM25F](research/01_bm25f.ipynb) | 0.588909 | Подбор параметров дал +0.000402 к варианту ДЗ2. |
| [CatBoost](research/02_catboost.ipynb) | 0.593917 | YetiRank на 12 признаках улучшил порядок топ-25 BM25F. |
| [CatBoost с nDCG@10](research/03_catboost_ndcg.ipynb) | 0.594009 | На 0.000092 выше классического YetiRank. |
| [BM25F + BGE](research/04_bge_reranker.ipynb) | 0.658828 | BGE переранжирует топ-25 BM25F. Этот вариант используется в `solution.py`. |
| [BM25F + CatBoost + BGE](research/05_catboost_bge.ipynb) | **0.659051** | Отбор топ-25 через CatBoost дал +0.000223 к прямому отбору BM25F. |
