"""Глобальна LightGBM по товарах: точковий і квантильний прогноз, backtest тими самими фолдами, SHAP.

Формат результатів сумісний з validation.backtest_panel: {товар: прогнози підряд по фолдах (len(origins) * H)}.
"""
import itertools

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as cfg
from .ml_features import FEATURES, build_frame


# =============================================================== навчання
def train_rows(frame: pd.DataFrame, origin: int, target: str) -> pd.DataFrame:
    """Рядки, ціль яких повністю відома до origin: останній тиждень вікна o' + k − 1 < origin."""
    known = frame["origin"] + frame["k"] - 1 < origin
    return frame[known & frame[target].notna()]


def fit(frame_train: pd.DataFrame, target: str, params: dict) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(**{**cfg.LGBM_BASE_PARAMS, **params})
    return model.fit(frame_train[FEATURES], frame_train[target])


def _to_panel_dict(pred: pd.DataFrame, skus, origins, h: int = cfg.H) -> dict:
    """(origin, sku, k, прогноз) -> {товар: масив прогнозів фолд за фолдом, крок за кроком}."""
    pred = pred.set_index(["sku", "origin", "k"])["pred"]
    return {sku: np.array([pred[(sku, o, k)] for o in origins for k in range(1, h + 1)]) for sku in skus}


def point_forecasts(frame: pd.DataFrame, origins, params: dict, skus=None) -> dict:
    """Точковий прогноз на кожен з H тижнів після кожного origin (модель перенавчається на кожному фолді)."""
    skus = frame["sku"].unique() if skus is None else skus
    out = []
    for o in origins:
        model = fit(train_rows(frame, o, "y_week"), "y_week", params)
        test = frame[(frame["origin"] == o) & frame["sku"].isin(skus)]
        out.append(test[["sku", "origin", "k"]].assign(
            pred=np.maximum(model.predict(test[FEATURES]), 0) * test["scale"].values))
    return _to_panel_dict(pd.concat(out), skus, origins)


def quantile_forecasts(frame: pd.DataFrame, origins, params: dict, quantiles=cfg.QUANTILES,
                       k: int = cfg.H, skus=None) -> pd.DataFrame:
    """Квантилі суми продажів за k тижнів після кожного origin, од. Рядки (origin, sku), колонки — рівні квантилів.
    Квантилі сортуємо по рядку: окремі моделі можуть «перехрещуватись»."""
    skus = frame["sku"].unique() if skus is None else skus
    out = []
    for o in origins:
        train = train_rows(frame, o, "y_window")
        test = frame[(frame["origin"] == o) & (frame["k"] == k) & frame["sku"].isin(skus)]
        preds = np.column_stack([fit(train, "y_window", {**params, "objective": "quantile", "alpha": q})
                                 .predict(test[FEATURES]) for q in quantiles])
        preds = np.sort(np.maximum(preds, 0), axis=1) * (test["scale"].values * k)[:, None]
        out.append(pd.DataFrame(preds, columns=quantiles, index=pd.MultiIndex.from_arrays(
            [test["origin"].values, test["sku"].values], names=["origin", "sku"])))
    return pd.concat(out)


# =============================================================== вибір гіперпараметрів
PARAM_GRID = {"objective": ["l2", "l1", "tweedie"], "num_leaves": [7, 15, 31]}


def inner_validation_origins(first_test_origin: int, n: int = cfg.INNER_VAL_ORIGINS,
                             step: int = cfg.STEP, h: int = cfg.H) -> list:
    """Origin для вибору гіперпараметрів: їхні вікна закінчуються ДО першого тестового тижня."""
    last = first_test_origin - h
    return list(range(last - step * (n - 1), last + 1, step))


def tune(frame: pd.DataFrame, panel: pd.DataFrame, val_origins: list, skus) -> pd.DataFrame:
    """WAPE (по тижнях) кожної комбінації PARAM_GRID на валідаційних origin. Тестові фолди не використовуються."""
    rows = []
    for values in itertools.product(*PARAM_GRID.values()):
        params = dict(zip(PARAM_GRID, values))
        preds = point_forecasts(frame, val_origins, params, skus)
        actual = np.concatenate([panel[s].iloc[o:o + cfg.H].values for s in skus for o in val_origins])
        pred = np.concatenate([preds[s] for s in skus])
        rows.append({**params, "WAPE, %": np.abs(actual - pred).sum() / actual.sum() * 100,
                     "Bias, %": (actual - pred).sum() / actual.sum() * 100})
    return pd.DataFrame(rows).sort_values("WAPE, %").reset_index(drop=True)


# =============================================================== перевірки
def frame_leak_free(panel: pd.DataFrame, total: pd.Series, price: pd.DataFrame, frame: pd.DataFrame, origins) -> bool:
    """Ознаки рядків з origin o перераховуємо з даних, ОБРІЗАНИХ до тижня o, і порівнюємо з таблицею."""
    for o in origins:
        cut = build_frame(panel.iloc[:o], total.iloc[:o], price.iloc[:o], origins=[o])
        full = frame[frame["origin"] == o]
        a = cut.sort_values(["k", "sku"])[FEATURES].values
        b = full.sort_values(["k", "sku"])[FEATURES].values
        if not np.allclose(a, b, equal_nan=True):
            return False
    return True


def quantile_coverage(qpred: pd.DataFrame, panel: pd.DataFrame, k: int = cfg.H) -> pd.Series:
    """Частка випадків, коли факт <= прогнозований квантиль. Для каліброваних квантилів ≈ рівню квантиля."""
    actual = np.array([panel[s].iloc[o:o + k].sum() for o, s in qpred.index])
    return pd.Series({q: (actual <= qpred[q].values).mean() for q in qpred.columns})


# =============================================================== explainability
def shap_values(model: lgb.LGBMRegressor, X: pd.DataFrame) -> pd.DataFrame:
    """TreeSHAP, вбудований у LightGBM: внесок кожної ознаки в прогноз (у масштабі цілі).
    Остання колонка `base` — середній прогноз; сума рядка = прогноз моделі."""
    contrib = model.booster_.predict(X[FEATURES], pred_contrib=True)
    return pd.DataFrame(contrib, columns=FEATURES + ["base"], index=X.index)


def quantile_loss(qpred: pd.DataFrame, panel: pd.DataFrame, k: int = cfg.H) -> float:
    """Зважений quantile loss (wQL): 2 · Σ pinball / Σ факт, усереднений по рівнях. Менше — краще;
    оцінює весь розподіл одразу (і точність, і ширину інтервалів)."""
    actual = np.array([panel[s].iloc[o:o + k].sum() for o, s in qpred.index])
    losses = []
    for q in qpred.columns:
        diff = actual - qpred[q].values
        losses.append(2 * np.maximum(q * diff, (q - 1) * diff).sum() / actual.sum())
    return float(np.mean(losses))
