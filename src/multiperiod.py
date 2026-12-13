"""Багатоперіодна MILP поповнення складу з ковзним горизонтом.

Щотижня (в кінці тижня t) розв'язуємо задачу на H = 4 тижні вперед і виконуємо лише перше замовлення:
- залишок переходить між тижнями (зберігання h за тиждень), нестача — втрачений продаж (маржа p);
- замовлення, зроблене в кінці тижня t+τ, приходить на початку тижня t+τ+L (lead time L);
- бінарна змінна «замовляти чи ні»: фіксована вартість K за замовлення товару і мінімальна партія (MOQ);
- тижневий бюджет закупівлі B.

Невизначеність — тижневі сценарії попиту з квантильної LightGBM (квантилі сум за 1…4 тижні),
зв'язані між товарами гаусовою копулою зі спільним фактором (ρ оцінюємо з історії до старту):
пік попиту б'є по всіх товарах одночасно, а не незалежно.
"""
import numpy as np
import pandas as pd
import pulp
from scipy.stats import norm

from . import config as cfg
from . import ml
from . import simulation as sim
from .ml_features import FEATURES, build_frame

MILP = "MILP, ковзний горизонт"
LGBM_Q_RULES = "LightGBM-квантиль + правила"
MA_SAFETY_RULES = "MA(8) + страховий запас + правила"
POLICIES = [MA_SAFETY_RULES, LGBM_Q_RULES, MILP]


# =============================================================== параметри
def common_shock_correlation(history: pd.DataFrame) -> float:
    """Частка тижневої «несподіванки» попиту, спільна для всіх товарів (ρ спільного фактора).

    r = log(1 + продажі) − log(1 + середнє за 8 попередніх тижнів), стандартизоване по товару.
    Для моделі зі спільним фактором Var(середнє по N товарах) = ρ + (1 − ρ) / N."""
    r = np.log1p(history) - np.log1p(history.rolling(8).mean().shift(1))
    r = r.iloc[9:]
    r = (r - r.mean()) / r.std()
    n = r.shape[1]
    var_mean = r.mean(axis=1).var()
    return float(np.clip((var_mean - 1 / n) / (1 - 1 / n), 0, 0.9))


def make_rules(history: pd.DataFrame, unit_price: pd.Series) -> sim.OrderRules:
    """MOQ = MOQ_WEEKS тижнів звичайних продажів (медіана за 26 тижнів), бюджет = BUDGET_SHARE × середня
    тижнева закупівля за 26 тижнів. Усе — лише з історії до старту."""
    recent = history.iloc[-26:]
    unit_cost = cfg.COST_SHARE * unit_price.loc[history.columns].values
    moq = np.ceil(cfg.MOQ_WEEKS * recent.median().values)
    budget = cfg.BUDGET_SHARE * (unit_cost * recent.mean().values).sum()
    return sim.OrderRules(cfg.ORDER_FIXED_COST, moq, budget, unit_cost)


def make_grid_models(frame: pd.DataFrame, start: int, params: dict, quantiles=cfg.QUANTILES) -> dict:
    """Квантильні LightGBM на суму за k = 1…4 тижні (k — ознака), навчені на даних до старту симуляції."""
    train = ml.train_rows(frame, start, "y_window")
    return {q: ml.fit(train, "y_window", {**params, "objective": "quantile", "alpha": q}) for q in quantiles}


# =============================================================== сценарії
def cumulative_quantiles(models: dict, panel: pd.DataFrame, total: pd.Series, price: pd.DataFrame,
                         origins: np.ndarray, h: int = cfg.H) -> np.ndarray:
    """Квантилі накопиченого попиту за 1…h тижнів: масив (origin, k, рівень, товар).
    Сортуємо по рівнях (без перехрещення) і робимо неспадними по k (сума за довше вікно не менша)."""
    n_skus = panel.shape[1]
    frame = build_frame(panel, total, price, origins=origins, ks=range(1, h + 1))
    units = (frame["scale"] * frame["k"]).values
    preds = np.stack([np.maximum(m.predict(frame[FEATURES]), 0) * units for m in models.values()], axis=-1)
    preds = preds.reshape(h, len(origins), n_skus, len(models))           # (k, origin, товар, рівень)
    preds = np.sort(preds, axis=-1)
    preds = np.maximum.accumulate(preds, axis=0)
    return preds.transpose(1, 0, 3, 2)                                      # (origin, k, рівень, товар)


def _inverse_cdf(u: np.ndarray, levels: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Квантиль рівня u для кожного товару: лінійна інтерполяція, хвости — лінійне продовження, не менше 0.
    u: (S, товар), q: (рівень, товар) -> (S, товар)."""
    lo = np.maximum(q[0] - (q[1] - q[0]) / (levels[1] - levels[0]) * levels[0], 0)
    hi = q[-1] + (q[-1] - q[-2]) / (levels[-1] - levels[-2]) * (1 - levels[-1])
    grid_p = np.concatenate([[0.0], levels, [1.0]])
    grid_q = np.vstack([lo, q, hi])
    return np.column_stack([np.interp(u[:, i], grid_p, grid_q[:, i]) for i in range(q.shape[1])])


def weekly_scenarios(cum_q: np.ndarray, levels, rho: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Тижневі сценарії (S, k, товар) з квантилів накопиченого попиту (k, рівень, товар).

    Для товару i в сценарії s беремо один рівень u_is = Φ(√ρ·z_s + √(1−ρ)·ε_is) для всіх k:
    накопичений попит C_k = Q_k(u), тижневий = C_k − C_{k−1}. Спільний z_s зв'язує товари."""
    levels = np.asarray(levels, dtype=float)
    n_skus = cum_q.shape[-1]
    z = rng.standard_normal((n, 1))
    eps = rng.standard_normal((n, n_skus))
    u = norm.cdf(np.sqrt(rho) * z + np.sqrt(1 - rho) * eps)
    cum = np.stack([_inverse_cdf(u, levels, cum_q[k]) for k in range(cum_q.shape[0])], axis=1)
    cum = np.maximum.accumulate(cum, axis=1)
    return np.diff(cum, axis=1, prepend=0)


# =============================================================== MILP
def solve_milp(on_hand: np.ndarray, arrivals: np.ndarray, scenarios: np.ndarray, holding: np.ndarray,
               shortage: np.ndarray, rules: sim.OrderRules, lead_time: int = cfg.SIM_LEAD_TIME,
               time_limit: int = cfg.MILP_TIME_LIMIT):
    """Одна задача ковзного горизонту. Повертає (замовлення зараз, статус розв'язувача, план на всі τ).

    Змінні: o_iτ ≥ 0 — замовлення (τ = 0…H−L), y_iτ ∈ {0,1}, s_iws ≥ 0 — продаж у тижні w сценарію s.
    Залишок не вводимо окремо: I_iws = I0 + Σ_{v≤w}(A_iv + o_i,v−L − s_ivs) ≥ 0.
    min  Σ K·y + (1/S) Σ_s Σ_w Σ_i [h_i·I_iws + p_i·(D_iws − s_iws)]
    s.t. s_iws ≤ D_iws;  I_iws ≥ 0;  MOQ_i·y_iτ ≤ o_iτ ≤ M_i·y_iτ;  Σ_i c_i·o_iτ ≤ B.

    Ефект кінця горизонту: без нього залишок після тижня H «нічого не вартий», і модель недозамовляє.
    Тому кредитуємо p_i·e_is, де e_is ≤ I_iHs і e_is ≤ D_iHs — залишок, що закриє попит наступного тижня
    (попит тижня H сценарію — його наближення)."""
    n_scen, h, n_skus = scenarios.shape
    taus = range(h - lead_time + 1)
    model = pulp.LpProblem("milp_replenishment", pulp.LpMinimize)
    o = {(i, t): pulp.LpVariable(f"o_{i}_{t}", lowBound=0) for i in range(n_skus) for t in taus}
    y = {(i, t): pulp.LpVariable(f"y_{i}_{t}", cat="Binary") for i in range(n_skus) for t in taus}
    s = {(i, w, k): pulp.LpVariable(f"s_{i}_{w}_{k}", lowBound=0, upBound=float(scenarios[k, w, i]))
         for i in range(n_skus) for w in range(h) for k in range(n_scen)}

    cum_arrivals = np.cumsum(arrivals[:h], axis=0)
    cost = []
    for i in range(n_skus):
        big_m = scenarios[:, :, i].sum(axis=1).max() * 2 + rules.moq[i] + 1
        for t in taus:
            model += o[i, t] >= rules.moq[i] * y[i, t]
            model += o[i, t] <= big_m * y[i, t]
            cost.append(rules.fixed_cost * y[i, t])
        for k in range(n_scen):
            cum_sales = 0
            for w in range(h):
                cum_orders = pulp.lpSum(o[i, t] for t in taus if t + lead_time <= w + 1)
                cum_sales = cum_sales + s[i, w, k]
                inventory = on_hand[i] + cum_arrivals[w, i] + cum_orders - cum_sales
                model += inventory >= 0
                cost.append((holding[i] * inventory + shortage[i] * (scenarios[k, w, i] - s[i, w, k])) / n_scen)
            carry = pulp.LpVariable(f"e_{i}_{k}", lowBound=0, upBound=float(scenarios[k, h - 1, i]))
            model += carry <= inventory
            cost.append(-shortage[i] * carry / n_scen)
    for t in taus:
        model += pulp.lpSum(rules.unit_cost[i] * o[i, t] for i in range(n_skus)) <= rules.budget
    model += pulp.lpSum(cost)
    status = model.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit, gapRel=cfg.MILP_GAP))
    plan = np.array([[o[i, t].value() or 0.0 for t in taus] for i in range(n_skus)])
    order_now = np.where(np.array([y[i, 0].value() or 0 for i in range(n_skus)]) > 0.5, plan[:, 0], 0.0)
    return order_now, pulp.LpStatus[status], plan


class RollingMILP:
    """Політика для simulation.run_policy: на кожному тижні — сценарії з власної історії траєкторії і MILP."""

    def __init__(self, setup: sim.SimSetup, models: dict, panel: pd.DataFrame, total: pd.Series,
                 rules: sim.OrderRules, rho: float, n_scenarios: int = cfg.MILP_SCENARIOS, seed: int = cfg.RANDOM_SEED):
        self.setup, self.rules, self.rho, self.n = setup, rules, rho, n_scenarios
        self.levels = np.array(list(models))
        self.origins = np.arange(setup.start, len(panel))
        self.cum_q = cumulative_quantiles(models, panel, total, setup.price, self.origins)
        self.rng = np.random.default_rng(seed)
        self.statuses = []

    def __call__(self, j: int, t: int, on_hand: np.ndarray, arrivals: np.ndarray) -> np.ndarray:
        scen = weekly_scenarios(self.cum_q[j], self.levels, self.rho, self.n, self.rng)
        order, status, _ = solve_milp(on_hand, arrivals, scen, self.setup.holding, self.setup.shortage,
                                      self.rules, self.setup.lead_time)
        self.statuses.append(status)
        return order


# =============================================================== порівняння політик
def simulate_with_rules(setup: sim.SimSetup, models: dict, rules: sim.OrderRules, rho: float, scenarios: list,
                        n_paths: int, seed: int = cfg.RANDOM_SEED) -> pd.DataFrame:
    """KPI трьох політик за однакових правил (фіксована вартість, MOQ, бюджет) на тих самих траєкторіях."""
    rows = []
    for scenario in scenarios:
        rng = np.random.default_rng(seed)
        for path_id in range(n_paths if scenario.noise else 1):
            demand, total = sim.demand_path(setup, scenario, rng)
            targets = sim.target_levels(setup, demand, total)
            runs = {
                MA_SAFETY_RULES: dict(targets=targets[sim.MA_SAFETY], rules=rules),
                LGBM_Q_RULES: dict(targets=targets[sim.LGBM_Q], rules=rules),
                MILP: dict(targets=targets[sim.LGBM_Q], rules=rules,
                           decide=RollingMILP(setup, models, demand, total, rules, rho, seed=seed + path_id)),
            }
            for policy, kw in runs.items():
                kpi = sim.run_policy(setup, demand.values, scenario=scenario, weeks=demand.index, **kw)
                rows.append({"сценарій": scenario.name, "траєкторія": path_id, "політика": policy, **kpi})
    return pd.DataFrame(rows)
