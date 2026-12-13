"""Шляхи до шарів даних і всі параметри проєкту в одному місці."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# --- шари даних
RAW_XLSX = DATA_DIR / "raw" / "online_retail_II.xlsx"

BRONZE_PATH = DATA_DIR / "bronze" / "transactions.parquet"

SILVER_PATH = DATA_DIR / "silver" / "transactions.parquet"
CLEANING_LOG_PATH = DATA_DIR / "silver" / "cleaning_log.csv"

GOLD_DIR = DATA_DIR / "gold"
GOLD_WEEKLY_PATH = GOLD_DIR / "weekly_total.parquet"      # загальний тижневий ряд + ознаки
GOLD_SKU_PATH = GOLD_DIR / "weekly_sku.parquet"           # матриця тиждень x товар
GOLD_PRODUCT_PATH = GOLD_DIR / "dim_product.parquet"      # довідник товарів
GOLD_PRICES_PATH = GOLD_DIR / "sku_weekly_prices.parquet" # ціни по тижнях (для оптимізації as-of)

# --- часовий ряд
WEEK_FREQ = "W-SUN"   # тижні Пн-Нд, мітка тижня = неділя (кінець тижня)
SEASON = 52

# --- очищення та аномалії
BIG_CANCEL_QTY = 1000      # скасування від цієї кількості шукаємо в парі з замовленням
ANOMALY_WINDOW = 9         # ковзна медіана, тижнів
ANOMALY_Z = 3.5            # поріг робастного z-score
SPIKE_FREE_FROM = "2011-01-01"  # з цієї дати піки не обрізаємо (тестовий період)

# --- валідація
H = 4          # горизонт прогнозу, тижнів
STEP = 2       # крок зсуву origin, тижнів
N_FOLDS = 13
RANDOM_SEED = 42

# --- оптимізація (припущення: в даних цього немає)
TOP_N_SKUS = 30
COST_SHARE = 0.60       # закупівельна ціна = 60% ціни продажу
SHORTAGE_SHARE = 0.40   # штраф за дефіцит = втрачена маржа = 40% ціни
HOLDING_SHARE = 0.15    # витрати на залишок = 15% закупівельної ціни за період
N_SCENARIOS = 200
MIN_FORECAST = 100      # відносні помилки беремо лише для прогнозів >= 100 од. за 4 тижні
CAPACITY_SHARE = 0.85   # склад вміщує на ~15% менше, ніж хоче план без обмежень
SERVICE_LEVEL = 0.95    # евристика для порівняння: запас під 95-й перцентиль сценаріїв
MIN_SCENARIO_ERRORS = 50  # фолд оцінюємо, лише якщо з попередніх фолдів є >= 50 помилок для сценаріїв
# чутливість: частка закупівельної ціни, втрачена на непроданій одиниці (0.15 — база, 1.0 — товар пропадає)
HOLDING_SHARE_GRID = [0.15, 1 / 3, 2 / 3, 1.0]

# --- складніші моделі (етап 2)
ML_TOP_SKUS = 300            # глобальна модель вчиться на топ-300 товарах (за продажами до 1-го тестового тижня)
ML_INTERMITTENT_SKUS = 100   # + випадкова вибірка переривчастих товарів (для Croston/TSB і перевірки LightGBM)
INTERMITTENT_ZERO_SHARE = (0.3, 0.8)   # частка тижнів без продажів за останні 52 тижні train
INTERMITTENT_MIN_UNITS = 100           # і хоча б 100 од. за цей рік
CROSTON_ALPHA = 0.1
TSB_BETA = 0.1
ML_MIN_HISTORY = 26          # origin, для якого рахуємо ознаки, має мати >= 26 тижнів історії
INNER_VAL_ORIGINS = 8        # гіперпараметри LightGBM обираємо на 8 origin ДО першого тестового фолду
QUANTILES = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
LGBM_BASE_PARAMS = {
    "n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 50,
    "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0,
    "random_state": RANDOM_SEED, "verbose": -1, "n_jobs": 4,
}

# --- симуляція складу (етап 4)
SIM_LEAD_TIME = 2            # тижнів від замовлення до надходження (замовлення в кінці тижня t -> приходить на початку t+L)
SIM_N_PATHS = 200            # Monte-Carlo траєкторій попиту на сценарій
SIM_COMMON_SIGMA = 0.10      # спільний для всіх товарів тижневий шок попиту (лог-нормальний)
SIM_IDIO_SIGMA = 0.25        # індивідуальний шум товару
SIM_SURGE = 0.40             # сценарій «сплеск попиту»: +40% у жовтні–листопаді
SIM_DELAY_EXTRA = 2          # сценарій «затримка постачання»: +2 тижні до lead time у жовтні–листопаді
SIM_CAPACITY_SHARE = 0.75    # сценарій «менше місця»: 75% від пікової потреби найкращої політики

# --- багатоперіодна MILP (етап 5; припущення — в даних цього немає)
ORDER_FIXED_COST = 20.0      # £ за кожне замовлення одного товару (оформлення, доставка, приймання)
MOQ_WEEKS = 2                # мінімальна партія = 2 тижні звичайних продажів товару
BUDGET_SHARE = 1.25          # тижневий бюджет закупівлі = 125% середньої тижневої закупівлі за пів року до старту
MILP_SCENARIOS = 40          # тижневих сценаріїв у кожній задачі ковзного горизонту
MILP_TIME_LIMIT = 30         # с на одну задачу
MILP_GAP = 0.01              # допустимий розрив оптимальності
MILP_N_PATHS = 10            # Monte-Carlo траєкторій для порівняння з MILP (кожна = 22 задачі MILP, ~1 хв)
