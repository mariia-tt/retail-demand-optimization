"""Monte-Carlo симуляція складу: багатоперіодна політика «поповнити до рівня S» з lead time, місткістю і шоками.

На відміну від одноперіодного ЛП, тут залишок явно переходить на наступний тиждень, замовлення приходять
із затримкою, а склад має обмежене місце. Політика щотижня (в кінці тижня t) замовляє
q = max(S_t − позиція, 0), де позиція = на складі + в дорозі, а S_t покриває попит наступних L тижнів:
замовлення приходить на початку тижня t+L, а наступне — ще через тиждень.

Траєкторії попиту: реальний продаж × лог-нормальний шум (спільний для всіх товарів + індивідуальний).
Прогнози на кожній траєкторії рахуються з її власної історії: політика «не знає» майбутнього шоку,
поки він не з'явиться в продажах. Моделі вчаться один раз на реальних даних до початку симуляції.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import config as cfg
from . import ml
from .ml_features import FEATURES, build_frame

MA_POINT = "MA(8), без страхового запасу"
MA_SAFETY = "MA(8) + страховий запас (норм., 95%)"
LGBM_POINT = "LightGBM, точковий"
LGBM_Q = "LightGBM, квантиль p/(p+h)"
POLICIES = [MA_POINT, MA_SAFETY, LGBM_POINT, LGBM_Q]


@dataclass
class Scenario:
    name: str
    surge: float = 0.0                     # +частка попиту в шоковому періоді
    delay_extra: int = 0                   # додаткові тижні доставки для замовлень, зроблених у шоковому періоді
    capacity: float = None                 # макс. позиція (склад + в дорозі), од.; None — без обмеження
    shock_months: tuple = (10, 11)         # жовтень–листопад: передріздвяний пік
    noise: bool = True                     # False — програти реальну історію без шуму
    delay_known: bool = False              # постачальник попередив: політики планують покриття на L + delay_extra тижнів

    def windows(self, weeks: pd.DatetimeIndex, start: int, lead_time: int) -> np.ndarray:
        """Скільки тижнів має покрити рішення j (кінець тижня start−1+j)."""
        decision_weeks = weeks[start - 1:len(weeks) - 1]
        w = np.full(len(decision_weeks), lead_time)
        if self.delay_known:
            w[np.isin(decision_weeks.month, self.shock_months)] += self.delay_extra
        return w


@dataclass
class SimSetup:
    """Усе, що не змінюється між траєкторіями: товари, ціни, моделі, стартовий тиждень."""
    panel: pd.DataFrame                    # реальні продажі, тиждень × товар
    total: pd.Series                       # загальний ряд (для ринкових ознак)
    price: pd.DataFrame                    # тиждень × товар, ціни (ознака моделі)
    unit_price: pd.Series                  # ціна товару на старт симуляції (для витрат)
    start: int                             # перший тиждень симуляції (позиція)
    point_model: object
    quantile_model: object
    ma_sigma: pd.Series                    # σ тижневої помилки MA(8) до старту (для страхового запасу)
    lead_time: int = cfg.SIM_LEAD_TIME
    shortage: np.ndarray = field(init=False)
    holding: np.ndarray = field(init=False)

    def __post_init__(self):
        cost = cfg.COST_SHARE * self.unit_price.values
        self.shortage = cfg.SHORTAGE_SHARE * self.unit_price.values          # втрачена маржа за одиницю
        self.holding = cfg.HOLDING_SHARE * cost / cfg.H                       # за тиждень (HOLDING_SHARE — за 4 тижні)


@dataclass
class OrderRules:
    """Обмеження реального замовлення (етап MILP): фіксована вартість кожного замовлення товару,
    мінімальна партія і тижневий бюджет закупівлі."""
    fixed_cost: float                      # £ за кожне ненульове замовлення одного товару
    moq: np.ndarray                        # мінімальна партія, од. (по товарах)
    budget: float                          # £ закупівлі на одне тижневе замовлення
    unit_cost: np.ndarray                  # закупівельна ціна, £/од.

    def apply(self, order: np.ndarray, urgency: np.ndarray) -> np.ndarray:
        """Правила для політики «поповнити до S» (як зробив би планувальник):
        дрібне замовлення округлюємо вгору до партії; якщо бюджету не вистачає — замовляємо товари
        у порядку терміновості (частка нестачі до рівня S), кожен повністю, поки є гроші;
        останній — частково, якщо залишок бюджету покриває хоча б мінімальну партію."""
        order = np.where((order > 0) & (order < self.moq), self.moq, order)
        if (self.unit_cost * order).sum() <= self.budget:
            return order
        out, left = np.zeros_like(order), self.budget
        for i in np.argsort(-urgency):
            if order[i] <= 0:
                continue
            qty = min(order[i], left / self.unit_cost[i])
            if qty >= self.moq[i]:
                out[i] = qty
                left -= qty * self.unit_cost[i]
        return out


def weekly_critical_ratio() -> float:
    """p / (p + h_тиждень): однаковий для всіх товарів, бо p і h пропорційні ціні."""
    p, h = cfg.SHORTAGE_SHARE, cfg.HOLDING_SHARE * cfg.COST_SHARE / cfg.H
    return p / (p + h)


def make_setup(frame: pd.DataFrame, panel: pd.DataFrame, total: pd.Series, price: pd.DataFrame,
               unit_price: pd.Series, start: int, point_params: dict, quantile_params: dict,
               lead_time: int = cfg.SIM_LEAD_TIME) -> SimSetup:
    """Навчаємо моделі на рядках, ціль яких відома до старту, і рахуємо σ помилки MA(8) за рік до старту."""
    point_model = ml.fit(ml.train_rows(frame, start, "y_week"), "y_week", point_params)
    q_params = {**quantile_params, "objective": "quantile", "alpha": weekly_critical_ratio()}
    quantile_model = ml.fit(ml.train_rows(frame, start, "y_window"), "y_window", q_params)

    hist = panel.iloc[:start]
    ma_error = (hist - hist.rolling(8).mean().shift(1)).iloc[-52:]
    return SimSetup(panel, total, price, unit_price.loc[panel.columns], start, point_model, quantile_model,
                    ma_error.std(), lead_time)


# =============================================================== цільові рівні S_t
def target_levels(setup: SimSetup, panel: pd.DataFrame, total: pd.Series, windows: np.ndarray = None) -> dict:
    """S для кожного рішення: рядок j — кінець тижня start−1+j (origin = start+j), колонки — товари.
    windows — скільки тижнів покриває кожне рішення (за замовчуванням lead time; максимум H)."""
    n, n_skus = panel.shape
    origins = np.arange(setup.start, n)
    windows = np.full(len(origins), setup.lead_time) if windows is None else np.asarray(windows)
    w = windows[:, None]
    hist_ma = panel.rolling(8).mean().values[origins - 1]

    frame = build_frame(panel, total, setup.price, origins=origins, ks=range(1, windows.max() + 1))
    k = frame["k"].values.reshape(-1, len(origins), n_skus)                 # (k, origin, товар)
    point = np.maximum(setup.point_model.predict(frame[FEATURES]), 0) * frame["scale"].values
    point = np.where(k <= windows[None, :, None], point.reshape(k.shape), 0).sum(axis=0)
    quant = np.maximum(setup.quantile_model.predict(frame[FEATURES]), 0) * frame["scale"].values * frame["k"].values
    quant = np.take_along_axis(quant.reshape(k.shape), (windows - 1)[None, :, None].repeat(n_skus, axis=2), axis=0)[0]

    z = norm.ppf(cfg.SERVICE_LEVEL)
    return {
        MA_POINT: w * hist_ma,
        MA_SAFETY: w * hist_ma + z * setup.ma_sigma.values * np.sqrt(w),
        LGBM_POINT: point,
        LGBM_Q: quant,
    }


# =============================================================== один прогін
def run_policy(setup: SimSetup, demand: np.ndarray, targets: np.ndarray, scenario: Scenario,
               weeks: pd.DatetimeIndex, trace: bool = False, decide=None, rules: OrderRules = None) -> dict:
    """Тиждень за тижнем: надходження -> продаж (нестача = втрачений продаж) -> витрати -> нове замовлення.
    trace=True — додатково повертає залишок і втрачені продажі по тижнях (тиждень × товар).

    targets — рівні S (рядок 0 задає стартовий залишок). decide(j, t, на_складі, надходження_наперед) -> замовлення —
    довільна політика (напр. MILP з ковзним горизонтом); тоді targets використовується лише для старту.
    rules — фіксована вартість, мінімальна партія, бюджет: для політики S застосовуються через rules.apply,
    MILP враховує їх сама."""
    start, n = setup.start, demand.shape[0]
    n_skus = demand.shape[1]
    arrivals = np.zeros((n + cfg.H + scenario.delay_extra + 1, n_skus))
    on_hand = targets[0].copy()                      # стартуємо з повним складом під перший цільовий рівень
    in_transit = np.zeros(n_skus)
    totals = {"holding": 0.0, "shortage": 0.0, "demand": 0.0, "sales": 0.0, "on_hand": 0.0, "stockout_weeks": 0,
              "orders": 0}
    on_hand_log, lost_log = [], []
    for j, t in enumerate(range(start, n)):
        on_hand += arrivals[t]
        in_transit -= arrivals[t]
        d = demand[t]
        sales = np.minimum(on_hand, d)
        lost = d - sales
        on_hand -= sales
        totals["holding"] += (setup.holding * on_hand).sum()
        totals["shortage"] += (setup.shortage * lost).sum()
        totals["demand"] += d.sum()
        totals["sales"] += sales.sum()
        totals["on_hand"] += on_hand.sum()
        totals["stockout_weeks"] += int((lost > 0).sum())
        if trace:
            on_hand_log.append(on_hand.copy())
            lost_log.append(lost)

        if t == n - 1:
            break
        if decide is not None:
            order = np.maximum(decide(j + 1, t, on_hand.copy(), arrivals[t + 1:t + 1 + cfg.H].copy()), 0)
        else:
            order = np.maximum(targets[j + 1] - on_hand - in_transit, 0)
            if rules is not None:
                order = rules.apply(order, urgency=order / np.maximum(targets[j + 1], 1e-9))
        totals["orders"] += int((order > 1e-6).sum())
        if scenario.capacity is not None:
            room = max(scenario.capacity - on_hand.sum() - in_transit.sum(), 0)
            if order.sum() > room:
                order *= room / order.sum()
        delay = setup.lead_time + (scenario.delay_extra if weeks[t].month in scenario.shock_months else 0)
        arrivals[t + delay] += order
        in_transit += order

    n_weeks = n - start
    kpi = {
        "витрати, £": totals["holding"] + totals["shortage"],
        "зберігання, £": totals["holding"],
        "втрачена маржа, £": totals["shortage"],
        "fill rate, %": totals["sales"] / totals["demand"] * 100,
        "середній залишок, од.": totals["on_hand"] / n_weeks,
        "тижнів з дефіцитом, %": totals["stockout_weeks"] / (n_weeks * n_skus) * 100,
    }
    if rules is not None:
        fixed = rules.fixed_cost * totals["orders"]
        kpi = {"витрати, £": kpi["витрати, £"] + fixed, "фіксовані витрати, £": fixed, **{k: v for k, v in kpi.items() if k != "витрати, £"},
               "замовлень": totals["orders"]}
    if trace:
        kpi["trace"] = {"on_hand": np.array(on_hand_log), "lost": np.array(lost_log), "weeks": weeks[start:n]}
    return kpi


# =============================================================== траєкторії
def demand_path(setup: SimSetup, scenario: Scenario, rng: np.random.Generator):
    """Траєкторія попиту і загального ряду: до старту — реальна історія, далі — реальність × шум × шок."""
    panel, total = setup.panel, setup.total
    n, n_skus = panel.shape
    weeks = panel.index
    mult_common = np.ones(n)
    mult = np.ones((n, n_skus))
    future = np.arange(n) >= setup.start
    if scenario.noise:
        sc, si = cfg.SIM_COMMON_SIGMA, cfg.SIM_IDIO_SIGMA
        common = rng.normal(-sc ** 2 / 2, sc, n)
        idio = rng.normal(-si ** 2 / 2, si, (n, n_skus))
        mult_common[future] = np.exp(common[future])
        mult[future] = np.exp(common[future, None] + idio[future])
    if scenario.surge:
        shock = future & np.isin(weeks.month, scenario.shock_months)
        mult_common[shock] *= 1 + scenario.surge
        mult[shock] *= 1 + scenario.surge
    path = pd.DataFrame(panel.values * mult, index=weeks, columns=panel.columns)
    return path, total * mult_common


def simulate(setup: SimSetup, scenarios: list, n_paths: int = cfg.SIM_N_PATHS,
             seed: int = cfg.RANDOM_SEED) -> pd.DataFrame:
    """Для кожного сценарію і траєкторії — KPI кожної політики. Усі політики бачать ту саму траєкторію."""
    rows = []
    for scenario in scenarios:
        rng = np.random.default_rng(seed)
        for path_id in range(n_paths if scenario.noise else 1):
            demand, total = demand_path(setup, scenario, rng)
            targets = target_levels(setup, demand, total, scenario.windows(demand.index, setup.start, setup.lead_time))
            for policy in POLICIES:
                kpi = run_policy(setup, demand.values, targets[policy], scenario, demand.index)
                rows.append({"сценарій": scenario.name, "траєкторія": path_id, "політика": policy, **kpi})
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Середні KPI по траєкторіях + частка траєкторій, де політика найдешевша."""
    mean = results.groupby(["сценарій", "політика"], sort=False).mean(numeric_only=True).drop(columns="траєкторія")
    best = results.loc[results.groupby(["сценарій", "траєкторія"])["витрати, £"].idxmin(), ["сценарій", "політика"]]
    share = (best.groupby("сценарій", sort=False)["політика"].value_counts(normalize=True)
                 .mul(100).rename("найдешевша, % траєкторій"))
    return mean.join(share).fillna({"найдешевша, % траєкторій": 0})
