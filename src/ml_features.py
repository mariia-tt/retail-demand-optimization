"""Ознаки для глобальної моделі по товарах (LightGBM).

Рядок = (товар, origin o, вікно k): «стоїмо в кінці тижня o−1, прогнозуємо тижні o … o+k−1».
Усі ознаки рахуються лише з історії series[:o], тож leakage немає за побудовою:
модель, що вчиться на рядках з o' + k − 1 < o, не бачить жодного тижня з тестового вікна.

Масштаб: товари відрізняються в сотні разів, тому ціль і лагові ознаки ділимо на `scale` — «норму» товару
(середній тижневий продаж за останні 26 тижнів до origin, не менше 1); у підписах це «× норми».
Так одна модель вчиться на «формі» попиту, а не на абсолютних обсягах.
"""
import numpy as np
import pandas as pd

from . import config as cfg

FEATURE_LABELS = {
    "lag1": "продажі тиждень тому, × норми",
    "lag2": "продажі 2 тижні тому, × норми",
    "lag3": "продажі 3 тижні тому, × норми",
    "lag4": "продажі 4 тижні тому, × норми",
    "ma4": "середнє за 4 тижні, × норми",
    "ma8": "середнє за 8 тижнів, × норми",
    "ma13": "середнє за 13 тижнів, × норми",
    "std8": "волатильність за 8 тижнів, × норми",
    "zero_share13": "частка тижнів без продажів (13 тижнів)",
    "weeks_since_sale": "тижнів з останнього продажу",
    "log_scale": "розмір товару: log норми",
    "price_ratio": "ціна зараз / ціна за півроку",
    "tot_momentum": "ринок: останні 4 тижні / 26 тижнів",
    "ly_week": "товар рік тому (цільовий тиждень), × норми",
    "ly_window": "товар рік тому (усе вікно), × норми",
    "tot_ly_week": "ринок рік тому: цільовий тиждень / база",
    "tot_ly_window": "ринок рік тому: вікно / база",
    "week_of_year": "тиждень року",
    "k": "довжина вікна / крок прогнозу",
}
FEATURES = list(FEATURE_LABELS)


# =============================================================== вибір товарів
def select_panel_skus(gold_sku: pd.DataFrame, first_origin: int, seed: int = cfg.RANDOM_SEED):
    """Товари для глобальної моделі — лише за даними ДО першого тестового тижня.
    Повертає (топ за обсягом, вибірка переривчастих)."""
    train = gold_sku.iloc[:first_origin]
    volume = train.sum().sort_values(ascending=False)
    top = volume.index[:cfg.ML_TOP_SKUS]

    last_year = train.iloc[-52:]
    zero_share = (last_year == 0).mean()
    lo, hi = cfg.INTERMITTENT_ZERO_SHARE
    candidates = [s for s in volume.index[cfg.ML_TOP_SKUS:]
                  if lo <= zero_share[s] <= hi and last_year[s].sum() >= cfg.INTERMITTENT_MIN_UNITS]
    rng = np.random.default_rng(seed)
    intermittent = pd.Index(sorted(rng.choice(candidates, size=cfg.ML_INTERMITTENT_SKUS, replace=False)))
    return top, intermittent


# =============================================================== ціни
def weekly_price_matrix(sku_prices: pd.DataFrame, weeks: pd.DatetimeIndex, skus) -> pd.DataFrame:
    """Медіанна ціна товару в кожному тижні (зважена кількістю рядків); тижні без продажів — остання відома ціна."""
    prices = sku_prices[sku_prices["StockCode"].isin(skus)]

    def weighted_median(g):
        order = np.argsort(g["Price"].values)
        cum = np.cumsum(g["n_lines"].values[order])
        return g["Price"].values[order][np.searchsorted(cum, cum[-1] / 2)]

    med = prices.groupby(["week", "StockCode"]).apply(weighted_median, include_groups=False)
    return med.unstack("StockCode").reindex(index=weeks, columns=skus).ffill()


# =============================================================== ознаки
def _asof(stat: pd.DataFrame, origins: np.ndarray) -> np.ndarray:
    """Значення статистики «на кінець тижня o−1» для кожного origin o (рядки) і товару (колонки)."""
    return stat.values[origins - 1]


def _window_mean(csum: np.ndarray, start: np.ndarray, length: int) -> np.ndarray:
    """Середнє series[start : start+length] через кумулятивні суми; NaN, якщо вікно виходить за межі даних."""
    end = start + length
    ok = (start >= 0) & (end <= csum.shape[0] - 1)
    out = np.full((len(start),) + csum.shape[1:], np.nan)
    out[ok] = (csum[end[ok]] - csum[start[ok]]) / length
    return out


def build_frame(panel: pd.DataFrame, total: pd.Series, price: pd.DataFrame,
                origins=None, ks=range(1, cfg.H + 1)) -> pd.DataFrame:
    """Довга таблиця ознак і цілей для всіх (origin, товар, k).

    panel  — тиждень × товар (продажі, од.);  total — загальний тижневий ряд (усі товари, quantity_clean);
    price  — тиждень × товар (ціна). origins — позиції тижнів; за замовчуванням усі, де є >= ML_MIN_HISTORY історії.
    Цілі: y_week = продажі тижня o+k−1 / scale;  y_window = середнє за тижні o … o+k−1 / scale (NaN, якщо ще невідомі).
    """
    n_weeks, skus = len(panel), panel.columns
    if origins is None:
        origins = np.arange(cfg.ML_MIN_HISTORY, n_weeks + 1)
    origins = np.asarray(origins)
    Y = panel.values.astype(float)
    T = total.values.astype(float)
    csum_y = np.vstack([np.zeros(Y.shape[1]), np.cumsum(Y, axis=0)])
    csum_t = np.concatenate([[0.0], np.cumsum(T)])

    # --- статистики «на кінець тижня t» (pandas rolling), беремо рядок o−1
    roll = panel.rolling
    scale = np.maximum(_asof(roll(26, min_periods=13).mean(), origins), 1.0)
    base = {
        "lag1": _asof(panel, origins), "lag2": _asof(panel.shift(1), origins),
        "lag3": _asof(panel.shift(2), origins), "lag4": _asof(panel.shift(3), origins),
        "ma4": _asof(roll(4).mean(), origins), "ma8": _asof(roll(8).mean(), origins),
        "ma13": _asof(roll(13).mean(), origins), "std8": _asof(roll(8).std(), origins),
    }
    base = {name: v / scale for name, v in base.items()}
    base["zero_share13"] = _asof((panel == 0).rolling(13).mean(), origins)

    last_sale = pd.DataFrame(np.where(Y > 0, np.arange(n_weeks)[:, None], np.nan), index=panel.index).ffill()
    base["weeks_since_sale"] = np.minimum(np.nan_to_num((origins - 1)[:, None] - last_sale.values[origins - 1], nan=52), 52)
    base["log_scale"] = np.log(scale)
    price_median = price.rolling(26, min_periods=1).median()
    base["price_ratio"] = _asof(price, origins) / _asof(price_median, origins)
    tot_mom = _window_mean(csum_t, origins - 4, 4) / _window_mean(csum_t, origins - 26, 26)
    base["tot_momentum"] = np.repeat(tot_mom[:, None], len(skus), axis=1)

    ly_base_t = _window_mean(csum_t, origins - 56, 4)          # ринок рік тому, 4 тижні перед «тим самим origin»
    all_weeks = panel.index.append(pd.date_range(panel.index[-1], periods=cfg.H + 1, freq=cfg.WEEK_FREQ)[1:])

    frames = []
    for k in ks:
        target_pos = origins + k - 1
        f = {name: v.ravel() for name, v in base.items()}
        f["ly_week"] = (_window_mean(csum_y, target_pos - 52, 1) / scale).ravel()
        f["ly_window"] = (_window_mean(csum_y, origins - 52, k) / scale).ravel()
        tot_week = _window_mean(csum_t, target_pos - 52, 1) / ly_base_t
        tot_win = _window_mean(csum_t, origins - 52, k) / ly_base_t
        f["tot_ly_week"] = np.repeat(tot_week, len(skus))
        f["tot_ly_window"] = np.repeat(tot_win, len(skus))
        f["week_of_year"] = np.repeat(all_weeks[target_pos].isocalendar().week.values.astype(float), len(skus))
        f["k"] = np.full(len(origins) * len(skus), float(k))

        y_week = _window_mean(csum_y, target_pos, 1) / scale
        y_window = _window_mean(csum_y, origins, k) / scale
        frame = pd.DataFrame(f)
        frame.insert(0, "sku", np.tile(np.asarray(skus), len(origins)))
        frame.insert(1, "origin", np.repeat(origins, len(skus)))
        frame["scale"] = scale.ravel()
        frame["y_week"] = y_week.ravel()
        frame["y_window"] = y_window.ravel()
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
