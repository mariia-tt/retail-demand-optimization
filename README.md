# Прогнозування попиту для оптимізації складу

Дані — [Online Retail II (UCI)](https://archive.ics.uci.edu/dataset/502/online+retail+ii): транзакції британського онлайн-гуртовика.

Логіка: прогноз тижневого попиту - розподіл невизначеності (квантильні прогнози) - стохастична оптимізація замовлення - пояснення рекомендації (SHAP) - Monte-Carlo симуляція сценаріїв складу.

## Структура

```
├── data/
│   ├── raw/online_retail_II.xlsx
│   ├── bronze/
│   ├── silver/
│   └── gold/
├── src/
│   ├── config.py        # шляхи, горизонт, фолди, припущення про витрати — усі параметри тут
│   ├── pipeline.py      # Bronze -> Silver -> Gold
│   ├── checks.py        # перевірки якості даних
│   ├── features.py      # ознаки загального ряду
│   ├── validation.py    # rolling-origin backtest, метрики, перевірка leakage
│   ├── models.py        # наївні бенчмарки, ETS, Ridge + Fourier, Croston / SBA / TSB
│   ├── ml_features.py   # ознаки «станом на origin» для глобальної моделі по товарах
│   ├── ml.py            # LightGBM: точковий і квантильний прогноз, вибір гіперпараметрів, SHAP
│   ├── optimization.py  # сценарії попиту, ЛП поповнення складу, перевірка політик на фолдах
│   ├── simulation.py    # Monte-Carlo симуляція складу: lead time, місткість, шоки
│   └── plots.py         # графіки для ноутбуків
├── notebooks/
│   ├── project_progress.ipynb   # етап Progress: EDA, валідація, бенчмарки, перша оптимізація
│   └── final_project.ipynb      # фінал: складніші моделі, explainability, prescriptive, симуляція
```

Правило шарів: ML-код (`validation`, `models`, `ml`, `optimization`, `simulation`) читає тільки gold.

## Запуск

Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.pipeline
python -m src.pipeline --rebuild
```

`final_project.ipynb` виконується повністю за ~10–12 хв (найдовше — перевірка політик з ЛП на всіх фолдах).
