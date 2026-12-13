"""Графіки для ноутбука — щоб клітинки ноутбука були короткими."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf

MAIN_COLOR = "#2C5F2D"
SECOND_COLOR = "#B85042"
# для порівняння політик: пара, що розрізняється і при дальтонізмі (перевірено валідатором палітри)
POLICY_COLORS = {"замовити = прогноз": "#b5b4ad", "ЛП": "#2a78d6", "запас під 95% сервісу": "#eb6834"}
WEEKDAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Нд"]


def setup_style():
    plt.rcParams["figure.figsize"] = (12, 4)
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")


def daily_sales(daily: pd.Series):
    by_weekday = daily.groupby(daily.index.dayofweek).mean()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [3, 1]})
    axes[0].plot(daily.index, daily.values, color=MAIN_COLOR, lw=0.7)
    axes[0].set_title("Продажі по днях, од.")
    axes[1].bar(WEEKDAYS, by_weekday.values, color=MAIN_COLOR)
    axes[1].set_title("Середні продажі за день тижня")
    plt.tight_layout()
    plt.show()


def revenue_and_countries(monthly_revenue: pd.Series, country_share: pd.Series, top: int = 6):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [2, 1]})
    axes[0].bar(monthly_revenue.index, monthly_revenue.values / 1e6, width=20, color=MAIN_COLOR)
    axes[0].set_title("Виручка по місяцях, £ млн")
    top_countries = country_share.head(top)[::-1]
    axes[1].barh(top_countries.index, top_countries.values, color=MAIN_COLOR)
    axes[1].set_title("Частка виручки за країнами, %")
    plt.tight_layout()
    plt.show()


def weekly_anomalies(gold_weekly: pd.DataFrame):
    flagged = gold_weekly[gold_weekly["is_spike"] | gold_weekly["is_closed_week"]]
    plt.plot(gold_weekly.index, gold_weekly["quantity"], color="lightgray", label="quantity (сирий)")
    plt.plot(gold_weekly.index, gold_weekly["quantity_clean"], color=MAIN_COLOR, label="quantity_clean")
    plt.scatter(flagged.index, flagged["quantity"], color=SECOND_COLOR, zorder=3, label="аномалії |z| > 3.5")
    plt.title("Тижневі продажі (одиниць)")
    plt.legend()
    plt.show()


def seasonality_and_acf(series: pd.Series, lags: int = 60):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    # накладаємо роки по номеру тижня; ISO-рік, бо тиждень з 1 січня може належати до минулого року
    iso = series.index.isocalendar()
    for year, color in [(2010, "lightgray"), (2011, MAIN_COLOR)]:
        in_year = (iso.year == year).values
        axes[0].plot(iso.week[in_year], series[in_year], color=color, label=str(year), lw=2)
    axes[0].set_title("Сезонність: продажі за тижнем року")
    axes[0].set_xlabel("тиждень року")
    axes[0].legend()
    plot_acf(series, lags=lags, ax=axes[1], color=MAIN_COLOR)
    axes[1].set_title("ACF тижневого ряду")
    plt.tight_layout()
    plt.show()


def pareto(total_quantity: pd.Series):
    cum_share = total_quantity.sort_values(ascending=False).cumsum() / total_quantity.sum()
    x = np.arange(1, len(cum_share) + 1) / len(cum_share) * 100
    plt.figure(figsize=(7, 3.5))
    plt.plot(x, cum_share.values * 100, color=MAIN_COLOR)
    plt.axhline(80, color=SECOND_COLOR, ls="--", lw=1)
    plt.xlabel("% асортименту")
    plt.ylabel("% обсягу продажів")
    plt.title("Крива Парето (ABC)")
    plt.show()


def backtest_folds(origins: list, h: int, start: int = 60):
    fig, ax = plt.subplots(figsize=(12, 3.5))
    for i, o in enumerate(origins):
        ax.barh(i, o - start, left=start, color="lightgray", height=0.6)   # train показуємо з тижня start
        ax.barh(i, h, left=o, color=MAIN_COLOR, height=0.6)
    ax.set_yticks(range(len(origins)))
    ax.set_yticklabels([f"фолд {i + 1}" for i in range(len(origins))], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"номер тижня (сірий — train, зелений — test на {h} тижні)")
    ax.set_title("Rolling-origin backtesting, expanding window")
    plt.show()


def backtest_forecasts(actual: pd.Series, predictions: dict, origins: list, h: int, start: int = 60):
    """Прогнози на непересічних фолдах (кожен другий), щоб кожен тиждень було видно один раз."""
    plt.plot(actual.index[start:], actual.iloc[start:], color="black", lw=1.5, label="факт")
    styles = [("Seasonal Naive", "lightgray"), ("ETS (Holt, damped)", SECOND_COLOR), ("Ridge + Fourier", MAIN_COLOR)]
    for name, color in styles:
        preds = predictions[name]
        for j in range(0, len(origins), 2):
            o = origins[j]
            plt.plot(actual.index[o:o + h], preds[j * h:(j + 1) * h], color=color, lw=2,
                     label=name if j == 0 else None)
    plt.axvline(actual.index[origins[0]], color="gray", ls=":")
    plt.title(f"Прогнози на {h} тижні вперед у backtest (загальний обсяг)")
    plt.legend()
    plt.show()


def policy_costs_by_fold(policy_costs: pd.DataFrame):
    """Фактичні витрати трьох політик на кожному фолді (згруповані стовпці)."""
    policies = list(POLICY_COLORS)
    x = np.arange(len(policy_costs))
    width = 0.27
    fig, ax = plt.subplots(figsize=(12, 4))
    for j, name in enumerate(policies):
        ax.bar(x + (j - 1) * width, policy_costs[name] / 1e3, width=width, color=POLICY_COLORS[name],
               edgecolor="white", linewidth=1.5, label=name)
    labels = [f"фолд {k}\n{d:%d.%m}" for k, d in zip(policy_costs.index, policy_costs["початок"])]
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("фактичні витрати, £ тис.")
    ax.set_title("Фактичні витрати на кожному фолді (топ-30 товарів, план на 4 тижні)")
    ax.legend(frameon=False)
    plt.show()


def lp_sensitivity(sensitivity: pd.DataFrame, value_col: str, label_col: str):
    """Сумарний виграш ЛП проти «замовити = прогноз» залежно від критичного відношення p/(p+h)."""
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ratios = sensitivity.index.values
    values = sensitivity[value_col].values
    ax.axhline(0, color="#8a8980", lw=1)
    ax.text(ratios.max(), 1.2, "0 = витрати «замовити = прогноз»", fontsize=8, color="#5e5d58", ha="right")
    ax.plot(ratios, values, color=POLICY_COLORS["ЛП"], lw=2, marker="o", markersize=8)
    for i, (r, v, lab) in enumerate(zip(ratios, values, sensitivity[label_col])):
        text = f"{v:+.0f}%  ({lab} фолдів)".replace("-", "−")
        if i == len(values) - 1:                 # остання точка — підпис знизу
            offset, ha = (0, -22), "center"
        elif i > 0 and values[i - 1] > v:        # лінія приходить згори — підпис праворуч
            offset, ha = (10, 6), "left"
        else:
            offset, ha = (0, 12), "center"
        ax.annotate(text, (r, v), textcoords="offset points", xytext=offset, ha=ha, fontsize=8, color="#3d3c38")
    ax.set_xlabel("p / (p + h) — наскільки дефіцит дорожчий за залишок")
    ax.set_ylabel("ЛП vs прогноз, %")
    ax.set_title("Чутливість: сумарний виграш ЛП за всі фолди")
    ax.set_ylim(min(values.min(), 0) - 12, max(values.max(), 0) + 12)
    plt.show()


# =============================================================== етап 2: складніші моделі, XAI, симуляція
# Категоріальна палітра (перевірена валідатором: CVD ΔE ≥ 12.6 для всіх пар); сірий — лише нейтральна опора.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
NEUTRAL = "#b5b4ad"
TEXT, TEXT_2 = "#191919", "#666666"


def _clean(ax):
    ax.grid(axis="y", visible=False)
    ax.tick_params(colors=TEXT_2, labelsize=9)


def model_comparison(tables: dict, metric: str = "WAPE (4 тижні), %", bias: str = "Bias, %"):
    """Малі мультиплікатори: сегмент -> горизонтальні стовпці моделей; найкраща — синя, підпис = метрика і bias."""
    fig, axes = plt.subplots(1, len(tables), figsize=(5 * len(tables), 3.6), sharex=False)
    for ax, (segment, table) in zip(np.atleast_1d(axes), tables.items()):
        t = table.sort_values(metric, ascending=False)
        best = t[metric].idxmin()
        colors = [BLUE if m == best else NEUTRAL for m in t.index]
        ax.barh(t.index, t[metric], color=colors, height=0.6, edgecolor="white", linewidth=2)
        for i, (m, row) in enumerate(t.iterrows()):
            ax.text(row[metric] + 1, i, f"{row[metric]:.0f}%  (bias {row[bias]:+.0f}%)".replace("-", "−"),
                    va="center", fontsize=8, color=TEXT)
        ax.set_xlim(0, t[metric].max() * 1.45)
        ax.set_title(segment, fontsize=11, color=TEXT)
        ax.set_xlabel(metric, color=TEXT_2)
        ax.grid(axis="y", visible=False)
    plt.tight_layout()
    plt.show()


def quantile_calibration(coverages: dict):
    """Рівень квантиля vs частка фактів нижче нього. Ідеал — діагональ."""
    colors = [BLUE, ORANGE, AQUA]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=1, ls="--")
    ax.text(0.22, 0.30, "ідеальна калібровка", rotation=45, fontsize=8, color=TEXT_2, ha="left", va="bottom")
    for (name, cov), color in zip(coverages.items(), colors):
        ax.plot(cov.index, cov.values, color=color, lw=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2, label=name)
    ax.set_xlabel("рівень квантиля", color=TEXT_2)
    ax.set_ylabel("частка фактів ≤ квантиля", color=TEXT_2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Калібровка розподілу попиту (топ-30, сума за 4 тижні)", fontsize=11)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    plt.show()


def quantile_fan(qpred: pd.DataFrame, panel: pd.DataFrame, sku: str, title: str, h: int = 4):
    """Віяло квантилів суми за 4 тижні по фолдах для одного товару + факт."""
    q = qpred.xs(sku, level="sku").sort_index()
    dates = panel.index[q.index] - pd.Timedelta(days=6)
    actual = [panel[sku].iloc[o:o + h].sum() for o in q.index]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.fill_between(dates, q[0.05], q[0.95], color=BLUE, alpha=0.15, lw=0, label="5–95%")
    ax.fill_between(dates, q[0.2], q[0.8], color=BLUE, alpha=0.3, lw=0, label="20–80%")
    ax.plot(dates, q[0.5], color=BLUE, lw=2, label="медіана")
    ax.scatter(dates, actual, color=TEXT, s=40, zorder=3, edgecolor="white", linewidth=2, label="факт")
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("продажі за 4 тижні, од.", color=TEXT_2)
    ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper left")
    plt.show()


def policy_sensitivity(table: pd.DataFrame, styles: dict, value_labels: dict):
    """Лінії «політика vs замовити = прогноз MA(8), %» залежно від p/(p+h); назви — на правих кінцях ліній.
    value_labels: {політика: зсув підпису значення в пікселях (>0 — над точкою, <0 — під нею)}; решта без підписів."""
    table = table.sort_index()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axhline(0, color=NEUTRAL, lw=1)
    x = table.index.values
    ax.text(x.max() + 0.02, 1.0, "0 = «замовити = прогноз MA(8)»", fontsize=8, color=TEXT_2)
    for name, color in styles.items():
        y = table[name].values.astype(float)
        ax.plot(x, y, color=color, lw=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2)
        if name in value_labels:
            for xi, yi in zip(x, y):
                ax.annotate(f"{yi:+.0f}%".replace("-", "−"), (xi, yi), textcoords="offset points",
                            xytext=(0, value_labels[name]), ha="center", va="center", fontsize=8, color=TEXT)
        label = name if name in value_labels else f"{name} ({y.mean():+.0f}%)".replace("-", "−")
        ax.annotate(label, (x[-1], y[-1]), textcoords="offset points", xytext=(12, 0), va="center",
                    fontsize=9, color=TEXT)
    ax.set_xlim(x.min() - 0.03, x.max() + 0.33)
    values = table[list(styles)].values.astype(float)
    ax.set_ylim(np.nanmin(values) - 5, max(np.nanmax(values), 0) + 5)
    ax.set_xlabel("p / (p + h) — наскільки дефіцит дорожчий за залишок", color=TEXT_2)
    ax.set_ylabel("фактичні витрати vs прогноз MA(8), %", color=TEXT_2)
    ax.set_title("Чутливість до вартості залишку: сума фактичних витрат за 10 фолдів", fontsize=11)
    plt.show()


def shap_importance(shap: pd.DataFrame, labels: dict, top: int = 12,
                    xlabel: str = "середній |SHAP|, одиниць за 4 тижні"):
    """Середній |SHAP| — наскільки кожна ознака в середньому зсуває прогноз."""
    imp = shap.drop(columns="base").abs().mean().sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh([labels[f] for f in imp.index], imp.values, color=BLUE, height=0.6, edgecolor="white", linewidth=2)
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_title("Що рухає прогноз LightGBM", fontsize=11)
    ax.grid(axis="y", visible=False)
    plt.show()


def shap_dependence(shap: pd.DataFrame, X: pd.DataFrame, feature: str, labels: dict,
                    ylabel: str = "внесок у прогноз, од. за 4 тижні"):
    """Значення ознаки vs її внесок у прогноз. Вісь Y обрізано по 1–99 перцентилю (поодинокі гіганти не стискають графік);
    вісь X — по 99-му перцентилю."""
    fig, ax = plt.subplots(figsize=(6, 3.8))
    x, y = X[feature], shap[feature]
    ax.scatter(x, y, s=10, color=BLUE, alpha=0.35, lw=0)
    ax.axhline(0, color=NEUTRAL, lw=1)
    lo, hi = np.nanpercentile(y, [1, 99])
    pad = (hi - lo) * 0.1
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(np.nanmin(x), np.nanpercentile(x, 99))
    ax.set_xlabel(labels[feature], color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.set_title(f"Як «{labels[feature]}» змінює прогноз", fontsize=11)
    plt.show()


def shap_waterfall(contrib: pd.Series, base: float, values: pd.Series, labels: dict, title: str, top: int = 7):
    """Пояснення одного прогнозу в одиницях товару: від середнього рівня до рекомендації.
    Збільшення — помаранчеві, зменшення — сині (диверг. пара); решта ознак — в «інші»."""
    order = contrib.abs().sort_values(ascending=False).index
    shown, rest = order[:top], contrib[order[top:]].sum()
    steps = [(f"{labels[f]} = {values[f]:.2f}", contrib[f]) for f in shown] + [("інші ознаки", rest)]
    fig, ax = plt.subplots(figsize=(9, 0.45 * (len(steps) + 2) + 1))
    level = base
    ax.barh(0, base, color=NEUTRAL, height=0.6)
    ax.text(base, 0, f"  {base:,.0f}", va="center", fontsize=8, color=TEXT)
    for i, (name, v) in enumerate(steps, start=1):
        ax.barh(i, v, left=level, color=ORANGE if v > 0 else BLUE, height=0.6)
        ax.text(max(level, level + v), i, f"  {v:+,.0f}".replace("-", "−"), va="center", fontsize=8, color=TEXT)
        level += v
    ax.barh(len(steps) + 1, level, color=TEXT_2, height=0.6)
    ax.text(level, len(steps) + 1, f"  {level:,.0f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(steps) + 2), ["середній прогноз моделі"] + [s[0] for s in steps] + ["рекомендація"],
                  fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("одиниць за 4 тижні", color=TEXT_2)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", visible=False)
    plt.show()


def simulation_costs(summary: pd.DataFrame, cost: str = "витрати, £", fill: str = "fill rate, %"):
    """Малі мультиплікатори по сценаріях: середні витрати політик (найдешевша — синя), підпис — fill rate."""
    scenarios = summary.index.get_level_values(0).unique()
    ncols = 3
    nrows = int(np.ceil(len(scenarios) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.2 * nrows), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    xmax = summary[cost].max() / 1e3 * 1.5
    for ax, scenario in zip(axes, scenarios):
        t = summary.loc[scenario].iloc[::-1]
        best = t[cost].idxmin()
        ax.barh(t.index, t[cost] / 1e3, color=[BLUE if p == best else NEUTRAL for p in t.index],
                height=0.6, edgecolor="white", linewidth=2)
        for i, (p, row) in enumerate(t.iterrows()):
            ax.text(row[cost] / 1e3 + 0.5, i, f"£{row[cost] / 1e3:.1f} тис. · сервіс {row[fill]:.0f}%",
                    va="center", fontsize=8, color=TEXT)
        ax.set_xlim(0, xmax)
        ax.set_title(scenario, fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", visible=False)
    for ax in axes[len(scenarios):]:
        ax.axis("off")
    for ax in axes[-ncols:]:
        ax.set_xlabel("середні витрати за сезон, £ тис.", color=TEXT_2)
    plt.tight_layout()
    plt.show()


def inventory_trace(traces: dict, demand: pd.Series, sku_idx: int, title: str):
    """Один товар в одній траєкторії: попит (сірі стовпці), залишок двох політик, тижні з дефіцитом."""
    colors = [ORANGE, BLUE]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    weeks = next(iter(traces.values()))["weeks"]
    ax.bar(weeks, demand.loc[weeks].values, width=5, color=NEUTRAL, label="попит за тиждень")
    for (name, tr), color in zip(traces.items(), colors):
        ax.plot(weeks, tr["on_hand"][:, sku_idx], color=color, lw=2, label=f"залишок: {name}")
        out = tr["lost"][:, sku_idx] > 0
        ax.scatter(weeks[out], np.zeros(out.sum()), color=color, marker="x", s=60, zorder=3, linewidths=2)
    ax.set_ylabel("одиниць", color=TEXT_2)
    ax.set_title(title + "  (× — тиждень з дефіцитом)", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    plt.show()


def milp_fixed_cost(results: pd.DataFrame, policies: list, k_col: str = "K, £"):
    """Витрати і кількість замовлень політик залежно від фіксованої вартості замовлення (реальна історія)."""
    colors = dict(zip(policies, [ORANGE, BLUE, AQUA]))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for metric, ax, scale, unit in [("витрати, £", axes[0], 1e3, "£ тис. за сезон"), ("замовлень", axes[1], 1, "замовлень за сезон")]:
        table = results.pivot_table(index=k_col, columns="політика", values=metric)[policies]
        x = table.index.values
        for p in policies:
            y = table[p].values / scale
            ax.plot(x, y, color=colors[p], lw=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2)
            ax.annotate(p, (x[-1], y[-1]), textcoords="offset points", xytext=(10, 0), va="center", fontsize=8, color=TEXT)
        ax.set_xlim(x.min() - 5, x.max() + 75)
        ax.set_xlabel("фіксована вартість одного замовлення K, £", color=TEXT_2)
        ax.set_ylabel(unit, color=TEXT_2)
        ax.set_ylim(0, None)
    axes[0].set_title("Фактичні витрати (з фіксованими)", fontsize=11)
    axes[1].set_title("Скільки разів замовляли", fontsize=11)
    plt.tight_layout()
    plt.show()
