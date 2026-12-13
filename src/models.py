"""Моделі прогнозу. Кожна функція: train (pd.Series) -> np.array з h прогнозами."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .config import CROSTON_ALPHA, H, SEASON, TSB_BETA


# --- наївні бенчмарки
def naive(train: pd.Series, h: int = H):
    return np.repeat(train.iloc[-1], h)


def seasonal_naive(train: pd.Series, h: int = H):
    # значення рік тому для кожного з наступних h тижнів (вони вже є в train)
    return train.iloc[-SEASON:-SEASON + h].values


def moving_average(train: pd.Series, window: int = 4, h: int = H):
    return np.repeat(train.iloc[-window:].mean(), h)


# --- перші робочі моделі
def ets_holt(train: pd.Series, h: int = H):
    """Holt із затухаючим трендом; сезонну компоненту не беремо — даних лише на 2 сезони."""
    model = ExponentialSmoothing(train, trend="add", damped_trend=True).fit()
    return model.forecast(h).values


def ridge_fourier(features: pd.DataFrame, alpha: float = 1.0, h: int = H):
    """Повертає функцію прогнозу: Ridge на ознаках з gold (level_lag4 + Фур'є).
    Тестові тижні — h тижнів одразу після останнього тижня train."""
    def forecast(train: pd.Series):
        X_train = features.loc[train.index].dropna()
        y_train = train.loc[X_train.index]
        start = features.index.get_loc(train.index[-1]) + 1
        X_test = features.iloc[start:start + h]

        mean, std = X_train.mean(), X_train.std()        # нормалізація тільки по train
        model = Ridge(alpha=alpha).fit((X_train - mean) / std, y_train)
        return model.predict((X_test - mean) / std)
    return forecast


# --- переривчастий попит (багато тижнів без продажів)
def croston(train: pd.Series, h: int = H, alpha: float = CROSTON_ALPHA, sba: bool = False):
    """Croston: окремо згладжуємо розмір ненульового продажу z і інтервал між продажами p; прогноз = z / p.
    sba=True — поправка Syntetos–Boylan (× (1 − α/2)): класичний Croston систематично завищує."""
    y = train.values
    nonzero = np.flatnonzero(y > 0)
    if len(nonzero) == 0:
        return np.zeros(h)
    z, p = y[nonzero[0]], nonzero[0] + 1.0
    gap = 1
    for t in range(nonzero[0] + 1, len(y)):
        if y[t] > 0:
            z += alpha * (y[t] - z)
            p += alpha * (gap - p)
            gap = 1
        else:
            gap += 1
    forecast = z / p * ((1 - alpha / 2) if sba else 1.0)
    return np.repeat(forecast, h)


def sba(train: pd.Series, h: int = H):
    return croston(train, h, sba=True)


def tsb(train: pd.Series, h: int = H, alpha: float = CROSTON_ALPHA, beta: float = TSB_BETA):
    """Teunter–Syntetos–Babai: згладжуємо ймовірність продажу (щотижня) і розмір продажу (лише коли він був).
    На відміну від Croston, прогноз падає, якщо товар давно не продавався (застарілий товар)."""
    y = train.values
    nonzero = np.flatnonzero(y > 0)
    if len(nonzero) == 0:
        return np.zeros(h)
    prob, z = 1.0 / (nonzero[0] + 1), y[nonzero[0]]
    for t in range(nonzero[0] + 1, len(y)):
        sold = y[t] > 0
        prob += beta * (sold - prob)
        if sold:
            z += alpha * (y[t] - z)
    return np.repeat(prob * z, h)
