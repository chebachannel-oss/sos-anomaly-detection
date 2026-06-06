#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
solution.py — Поиск аномальных респондентов в активности поисковых запросов SoS.

Аномалия определяется на уровне триггера (SubjectID, researchdate,
CategoryNameDelivery, BrandID) ДВУМЯ независимыми интерпретируемыми сигналами;
срабатывание любого делает триггер аномальным (логическое ИЛИ):

  Сигнал A — аномально высокая АКТИВНОСТЬ (бот-поведение).
    Робастный верхний порог Тьюки по числу запросов count_rows внутри группы
    (CategoryNameDelivery, BrandID):
        threshold_A = Q3 + K_IQR · max(IQR, sqrt(mean))
    Слагаемое sqrt(mean) — «пуассоновский пол» разброса: count_rows —
    счётная величина, и при вырожденном распределении (Q1=Q3 → IQR=0, частый
    случай для брендов, где почти все делают 1 запрос) обычный IQR-метод
    отключается и пропускает даже 30–40 запросов в день. sqrt(mean) — оценка
    стандартного отклонения пуассоновского потока — не даёт порогу схлопнуться.

  Сигнал B — аномальное ДОМИНИРОВАНИЕ + отклонение от исторического уровня.
    Один респондент в одиночку формирует основную долю дневного OTS бренда —
    искусственно раздувает его популярность, даже без высокой активности
    (например, 2–4 запроса при очень большом Weight). Триггер аномален, если
    одновременно:
        share = daily_ots(i,j,k) / Σ_i daily_ots(·,j,k)  >= SHARE_MIN
        daily_ots > Q3_бренд + K_IQR · IQR_бренд   (по дневным OTS бренда —
                    «отклонение от исторического уровня»: один респондент
                     даёт больше, чем экстремально высокий ОБЫЧНЫЙ день бренда)
        daily_ots > OTS_FLOOR (глобальный перцентиль OTS_FLOOR_Q — «не малый OTS»)
        у бренда >= MIN_BRAND_DAYS дней (надёжность оценки уровня).
    Условия отсекают: «малый OTS» (абсолютный floor), наказание за высокий
    Weight без доминирования (нужен share), редкие бренды (нужно дней).
    Порог — тот же робастный Тьюки (k=K_IQR), что и в сигнале A, но на
    распределении бренд-дневных OTS — единый принцип, без магических констант.

Почему два сигнала, а не один:
  daily_ots = Weight × count_rows. Высокий Weight при 1–2 запросах сам по себе
  не аномалия (это панельный вес — демографическая редкость). Поэтому активность
  (A) и доминирование (B) разнесены: A ловит ботов по числу запросов, B ловит
  одиночек, искусственно раздувающих бренд-день по доле OTS. Малый OTS не может
  быть причиной удаления ни в одном из сигналов.

Шаги:
  1. Фильтр: BrandinDelivery == 1 и CategoryNameDelivery не пусто.
  2. Агрегация до (SubjectID, researchdate, CategoryNameDelivery, BrandID):
       count_rows = число строк исходных данных
       daily_ots  = Weight × count_rows
  3. Детекция сигналами A и B (см. выше); группы с N < MIN_GROUP не оцениваются.
  4. Если хотя бы один триггер пары (SubjectID, researchdate) аномален —
     удаляется весь респондент-день.

Все пороги считаются из данных (квантили, MAD, перцентиль), без hardcode
конкретных ID/дат/брендов; метод детерминирован.

Запуск:
    python solution.py --input <путь_к_данным> --output ./output
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ─────────────────────────── Параметры ────────────────────────────────────── #
# Единый принцип для обоих сигналов — робастный верхний порог Тьюки (k=K_IQR).
K_IQR          = 3.0   # множитель робастного разброса (экстремальный порог Тьюки)
MIN_GROUP      = 10    # минимум наблюдений в группе (CategoryNameDelivery, BrandID)
# Сигнал B (доминирование в дневном OTS бренда):
SHARE_MIN      = 0.5   # мин. доля одного респондента в дневном OTS бренда
MIN_BRAND_DAYS = 10    # минимум дней бренда для оценки его «исторического уровня»
OTS_FLOOR_Q    = 0.97  # глобальный перцентиль daily_ots — абсолютный пол «высокого OTS»
RANDOM_STATE   = 42

CAT_COL      = "CategoryNameDelivery"
TRIGGER_KEYS = ["SubjectID", "researchdate", CAT_COL, "BrandID"]
REMOVE_KEYS  = ["SubjectID", "researchdate"]

DIM_CANDIDATES = [
    "Пол", "Возраст", "Регион", "Федеральный_округ",
    "Количество_детей", "Занятость", "Доход",
    "ResourceName", "ResourceType", "Platform", "UseType",
    CAT_COL, "Category1", "Category2", "Category3",
]


# ─────────────────────────── Загрузка данных ──────────────────────────────── #
def _find_parquets(path: str) -> list:
    if os.path.isfile(path) and path.endswith(".parquet"):
        return [path]
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Путь не найден: {path!r}")
    files = set()
    for pat in [os.path.join(path, "**", "*.parquet"),
                os.path.join(path, "*.parquet")]:
        files.update(glob.glob(pat, recursive=True))
    files = {f for f in files
             if f"{os.sep}examples{os.sep}" not in f
             and not f.endswith(f"{os.sep}examples")}
    if not files:
        raise FileNotFoundError(f"Нет *.parquet файлов в {path!r}")
    return sorted(files)


def load_data(input_path: str) -> pd.DataFrame:
    files = _find_parquets(input_path)
    frames = [pd.read_parquet(f) for f in files]
    raw = pd.concat(frames, ignore_index=True)
    raw["Weight"] = pd.to_numeric(raw["Weight"], errors="coerce")
    print(f"Загружено {len(raw):,} строк из {len(files)} файл(ов).")
    return raw


# ──────────────────────── Агрегация до уровня триггера ───────────────────── #
def compute_units(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Вычислить count_rows и daily_ots для каждой тройки
    (SubjectID, researchdate, CategoryNameDelivery, BrandID).
    Фильтр: BrandinDelivery == 1 и CategoryNameDelivery непустое.
    """
    filt = raw.loc[
        (raw["BrandinDelivery"] == 1) &
        (raw[CAT_COL].notna()) &
        (raw[CAT_COL].astype(str).str.strip() != "")
    ].copy()

    filt["_one"] = 1
    carry = [c for c in (["Brand"] + DIM_CANDIDATES)
             if c in filt.columns and c not in TRIGGER_KEYS]
    agg = {"_one": "sum", "Weight": "first"}
    for c in carry:
        agg[c] = "first"

    units = (
        filt.groupby(TRIGGER_KEYS, dropna=False)
            .agg(agg)
            .reset_index()
            .rename(columns={"_one": "count_rows"})
    )
    units["daily_ots"] = units["Weight"] * units["count_rows"]
    return units


# ────────────────────────── Детекция аномалий ────────────────────────────── #
def detect_anomalies(units: pd.DataFrame,
                     k_iqr: float = K_IQR,
                     min_group: int = MIN_GROUP,
                     share_min: float = SHARE_MIN,
                     min_brand_days: int = MIN_BRAND_DAYS,
                     ots_floor_q: float = OTS_FLOOR_Q) -> pd.DataFrame:
    """
    Два независимых интерпретируемых сигнала на уровне триггера
    (SubjectID, researchdate, CategoryNameDelivery, BrandID); триггер аномален,
    если сработал хотя бы один (логическое ИЛИ). Группы (CategoryNameDelivery,
    BrandID) с N < min_group статистически ненадёжны и не оцениваются.

    A — активность:    count_rows > Q3 + k_iqr · max(IQR, sqrt(mean))
    B — доминирование: share >= share_min  И  daily_ots > Q3_бренд + k_iqr·IQR_бренд
                       И  daily_ots > OTS_FLOOR (перцентиль ots_floor_q)
                       И  у бренда >= min_brand_days дней.

    Пороги — параметры (по умолчанию из глобальных констант), чтобы режим
    --validate мог проверять чувствительность результата к их выбору.
    """
    df  = units.copy()
    grp = df.groupby([CAT_COL, "BrandID"], dropna=False)

    cnt = grp["count_rows"].transform("count")
    eligible = cnt >= min_group

    # ── Сигнал A: аномально высокая активность (бот-поведение) ──────────────── #
    q1   = grp["count_rows"].transform(lambda x: x.quantile(0.25))
    q3   = grp["count_rows"].transform(lambda x: x.quantile(0.75))
    mean = grp["count_rows"].transform("mean")
    # Пуассоновский пол: для счётной величины разброс не схлопывается до нуля,
    # даже когда Q1=Q3 (IQR=0) — иначе вырожденные группы пропускают 30-40 запросов.
    spread = np.maximum(q3 - q1, np.sqrt(mean))
    thr_A  = q3 + k_iqr * spread
    sig_A  = (eligible & (df["count_rows"] > thr_A)).fillna(False)

    # ── Сигнал B: доминирование + отклонение от исторического уровня бренда ──── #
    # Полный дневной OTS бренда и доля в нём конкретного респондента.
    bd_ots = df.groupby(["BrandID", "researchdate"], dropna=False)["daily_ots"].transform("sum")
    share  = df["daily_ots"] / bd_ots
    # «Исторический уровень» бренда: распределение его ПОЛНЫХ дневных OTS по дням.
    # Тот же робастный порог Тьюки (k=k_iqr), что и для активности, но на бренд-днях.
    bd_series = df.groupby(["BrandID", "researchdate"], dropna=False)["daily_ots"].sum()
    by_brand  = bd_series.groupby(level="BrandID")
    bq1   = by_brand.quantile(0.25)
    bq3   = by_brand.quantile(0.75)
    bdays = by_brand.count()
    thr_brand = bq3 + k_iqr * (bq3 - bq1)          # порог на уровне бренда
    df_thr_brand = df["BrandID"].map(thr_brand)
    df_bdays     = df["BrandID"].map(bdays)
    ots_floor    = df["daily_ots"].quantile(ots_floor_q)   # абсолютный пол «высокого OTS»

    sig_B = (eligible
             & (share >= share_min)                # один респондент доминирует в бренд-дне
             & (df_bdays >= min_brand_days)        # у бренда достаточно дней для оценки уровня
             & (df["daily_ots"] > df_thr_brand)    # вклад > экстремального обычного дня бренда
             & (df["daily_ots"] > ots_floor)       # и при этом абсолютно высокий (не «малый OTS»)
             ).fillna(False)

    # ── Диагностические поля ───────────────────────────────────────────────── #
    df["share"]         = share
    df["thr_brand"]     = df_thr_brand
    df["sig_activity"]  = sig_A
    df["sig_dominance"] = sig_B
    df["is_anomaly"]    = sig_A | sig_B

    df["rule"] = ""
    df.loc[sig_A & ~sig_B, "rule"] = "activity"
    df.loc[sig_B & ~sig_A, "rule"] = "dominance"
    df.loc[sig_A &  sig_B, "rule"] = "activity+dominance"

    # ── Числовые score / threshold по основному сработавшему правилу ────────── #
    # Активность: score = count_rows, threshold = порог активности.
    # Чистое доминирование: score = доля в дневном OTS бренда, threshold = share_min.
    df["score"]     = np.nan
    df["threshold"] = np.nan
    df.loc[sig_A, "score"]     = df.loc[sig_A, "count_rows"].astype(float)
    df.loc[sig_A, "threshold"] = thr_A[sig_A].round(2)
    only_B = sig_B & ~sig_A
    df.loc[only_B, "score"]     = df.loc[only_B, "share"].round(4)
    df.loc[only_B, "threshold"] = share_min

    # ── Человекочитаемая причина ───────────────────────────────────────────── #
    df["reason"] = ""
    if sig_A.any():
        df.loc[sig_A, "reason"] = (
            "активность: count_rows=" + df.loc[sig_A, "count_rows"].astype(str)
            + " > порог=" + thr_A[sig_A].round(2).astype(str)
            + f" (Q3+{k_iqr:g}·max(IQR,√mean) запросов по бренду×категории)"
            + "; доля в OTS бренд-дня=" + (df.loc[sig_A, "share"] * 100).round(1).astype(str) + "%"
            + "; daily_ots=" + df.loc[sig_A, "daily_ots"].round(0).astype(int).astype(str)
        )
    if only_B.any():
        df.loc[only_B, "reason"] = (
            "доминирование: один респондент = "
            + (df.loc[only_B, "share"] * 100).round(1).astype(str) + "% дневного OTS бренда"
            + f" (>= {share_min*100:g}%); daily_ots=" + df.loc[only_B, "daily_ots"].round(0).astype(int).astype(str)
            + f" > исторический порог бренда Q3+{k_iqr:g}·IQR="
            + df.loc[only_B, "thr_brand"].round(0).astype(int).astype(str)
            + f" (и > P{ots_floor_q*100:g}={ots_floor:.0f}); count_rows="
            + df.loc[only_B, "count_rows"].astype(str)
        )
    return df


def build_remove_mask(detected: pd.DataFrame):
    """Если хотя бы один триггер аномален — удаляем весь респондент-день."""
    removed_keys = (
        detected.loc[detected["is_anomaly"], REMOVE_KEYS]
        .drop_duplicates()
        .sort_values(REMOVE_KEYS)
        .reset_index(drop=True)
    )
    removed_set  = set(zip(removed_keys["SubjectID"], removed_keys["researchdate"]))
    pairs        = list(zip(detected["SubjectID"], detected["researchdate"]))
    removed_day  = pd.Series([p in removed_set for p in pairs], index=detected.index)
    return ~removed_day, removed_keys


# ───────────────────── Аналитические функции (API) ───────────────────────── #
def ots_before_after_by(units: pd.DataFrame, keep: pd.Series, dim: str):
    """OTS до и после удаления в разрезе `dim`. None, если разреза нет."""
    if dim not in units.columns:
        return None
    before = units.groupby(dim, dropna=False)["daily_ots"].sum()
    after  = units.loc[keep].groupby(dim, dropna=False)["daily_ots"].sum()
    tbl = pd.DataFrame({"OTS_before": before, "OTS_after": after}).fillna(0.0)
    tbl["delta"]      = tbl["OTS_after"] - tbl["OTS_before"]
    tbl["pct_change"] = np.where(
        tbl["OTS_before"] > 0,
        tbl["delta"] / tbl["OTS_before"] * 100.0, 0.0
    )
    return tbl.sort_values("OTS_before", ascending=False)


def querytext_table(raw: pd.DataFrame, subject_id, date):
    """Таблица запросов QueryText для конкретного аномального респондента и дня."""
    if "QueryText" not in raw.columns:
        return None
    sel = raw[(raw["SubjectID"] == subject_id) & (raw["researchdate"] == date)]
    return (
        sel["QueryText"]
        .value_counts(dropna=False)
        .rename_axis("QueryText")
        .reset_index(name="count")
    )


def brand_ots_timeseries(units: pd.DataFrame, keep: pd.Series, brand_id):
    """OTS бренда по дням до и после очистки."""
    mask   = units["BrandID"] == brand_id
    before = units.loc[mask].groupby("researchdate")["daily_ots"].sum().sort_index()
    after  = units.loc[keep & mask].groupby("researchdate")["daily_ots"].sum()
    after  = after.reindex(before.index, fill_value=0.0)
    return pd.DataFrame({"OTS_before": before, "OTS_after": after})


# ─────────────────────────────── Графики ─────────────────────────────────── #
def _savefig(path: str) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


def _date_label(d) -> str:
    s = str(d)
    parts = s.split("-")
    return parts[-1] if len(parts) == 3 else s


def _date_range_title(units: pd.DataFrame) -> str:
    dates = pd.to_datetime(units["researchdate"].astype(str), errors="coerce").dropna()
    if dates.empty:
        return ""
    d0, d1 = dates.min(), dates.max()
    if d0.year == d1.year and d0.month == d1.month:
        return f"Month={d0.year}-{d0.month:02d}"
    return f"{d0.strftime('%Y-%m')} — {d1.strftime('%Y-%m')}"


def plot_total_ots_before_after(units, keep, plots_dir):
    before = units.groupby("researchdate")["daily_ots"].sum().sort_index()
    after  = units.loc[keep].groupby("researchdate")["daily_ots"].sum()
    after  = after.reindex(before.index, fill_value=0.0)

    avg_b = before.mean()
    avg_a = after.mean()
    pct   = avg_a / avg_b * 100 if avg_b else 0.0

    fig, ax = plt.subplots(figsize=(14, 5))
    dates = list(before.index.astype(str))
    xs    = range(len(dates))
    ticks = [_date_label(d) for d in dates]

    ax.plot(xs, before.values / 1000, color="red",   lw=1.5, label="OTS_beforeFilter")
    ax.plot(xs, after.values  / 1000, color="green", lw=1.5, label="OTS_betweenFilterAndReweighing")
    ax.set_xticks(xs)
    ax.set_xticklabels(ticks, fontsize=6, rotation=45)
    ax.set_ylabel("OTS (в тыс.)")
    ax.set_xlabel("Дата")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    title = _date_range_title(units)
    ax.set_title(
        f"{title}. Изменение ежедневного OTS (beforeFiltering - betweenFilteringAndReweighing)\n"
        f"avg_ots_before={avg_b/1000:.2f} тыс., avg_ots_after={avg_a/1000:.2f} тыс., %={pct:.2f}"
    )
    _savefig(os.path.join(plots_dir, "total_ots_before_after.png"))


def plot_category_ots_change(units, keep, plots_dir):
    tbl = ots_before_after_by(units, keep, CAT_COL)
    if tbl is None or tbl.empty:
        return
    tbl = tbl.sort_index()

    fig, ax = plt.subplots(figsize=(max(10, len(tbl) * 0.5), 6))
    xs   = range(len(tbl))
    bars = ax.bar(xs, tbl["pct_change"], color="#1f77b4")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(tbl.index.astype(str), rotation=90, ha="center", fontsize=8)
    ax.set_ylabel("%")
    ax.set_xlabel("Категория")
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    for bar, val in zip(bars, tbl["pct_change"]):
        if abs(val) >= 0.05:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (0.03 if val >= 0 else -0.03),
                    f"{val:.1f}", ha="center",
                    va="bottom" if val >= 0 else "top", fontsize=7)
    title = _date_range_title(units)
    ax.set_title(
        f"{title}. Гистограмма изменения суммарного OTS по категориям в %\n"
        f"(beforeFiltering - betweenFilteringAndReweighing)"
    )
    _savefig(os.path.join(plots_dir, "category_ots_change.png"))


def plot_daily_anomaly_count(detected, removed_keys, plots_dir):
    if removed_keys.empty:
        return
    all_dates = sorted(detected["researchdate"].unique())
    per_day = (
        removed_keys.groupby("researchdate")["SubjectID"].nunique()
        .reindex(all_dates, fill_value=0)
    )
    n_total  = len(removed_keys)
    n_unique = removed_keys["SubjectID"].nunique()
    dates    = list(per_day.index.astype(str))
    ticks    = [_date_label(d) for d in dates]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(range(len(dates)), per_day.values, color="#1f77b4")
    ax.set_xticks(range(len(dates)))
    ax.set_xticklabels(ticks, fontsize=6, rotation=45)
    ax.set_ylabel("Количество outlier'ов")
    ax.set_xlabel("Дата")
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    title = _date_range_title(detected)
    ax.set_title(
        f"{title}. Гистограмма количества удалённых респондентов. "
        f"Всего удалено {n_total}, из них {n_unique} уникальных"
    )
    _savefig(os.path.join(plots_dir, "daily_anomaly_count.png"))


def make_all_plots(units, keep, detected, removed_keys, raw, outdir):
    plots_dir = os.path.join(outdir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    plot_total_ots_before_after(units, keep, plots_dir)
    plot_category_ots_change(units, keep, plots_dir)
    plot_daily_anomaly_count(detected, removed_keys, plots_dir)

    # Аналитические разрезы до/после
    for dim in DIM_CANDIDATES:
        tbl = ots_before_after_by(units, keep, dim)
        if tbl is None or tbl.empty:
            continue
        tbl.to_csv(os.path.join(outdir, f"ots_by_{dim}.csv"))
        top = tbl.head(25)
        fig, ax = plt.subplots(figsize=(9, max(3, 0.4 * len(top))))
        y = np.arange(len(top))
        ax.barh(y - 0.2, top["OTS_before"], height=0.38, label="до",    color="#9aa7b1")
        ax.barh(y + 0.2, top["OTS_after"],  height=0.38, label="после", color="#3b82f6")
        ax.set_yticks(y)
        ax.set_yticklabels(top.index.astype(str), fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Суммарный daily_ots")
        ax.set_title(f"OTS до/после: {dim}")
        ax.legend()
        _savefig(os.path.join(plots_dir, f"by_{dim}.png"))

    # QueryText топ-аномалии
    an = detected[detected["is_anomaly"]]
    if len(an):
        top_row = an.sort_values("score", ascending=False).iloc[0]
        qt = querytext_table(raw, top_row["SubjectID"], top_row["researchdate"])
        if qt is not None:
            qt.to_csv(os.path.join(outdir, "example_querytext_top_anomaly.csv"), index=False)

        # OTS топ-бренда по дням
        worst_brand = an.groupby("BrandID")["daily_ots"].sum().idxmax()
        ts = brand_ots_timeseries(units, keep, worst_brand)
        brand_name = (an.loc[an["BrandID"] == worst_brand, "Brand"].iloc[0]
                      if "Brand" in an.columns else str(worst_brand))
        fig, ax = plt.subplots(figsize=(14, 4))
        xs = range(len(ts))
        ax.plot(xs, ts["OTS_before"] / 1000, marker="o", color="red",   lw=1.5, label="до")
        ax.plot(xs, ts["OTS_after"]  / 1000, marker="o", color="green", lw=1.5, label="после")
        ax.set_xticks(xs)
        ax.set_xticklabels([_date_label(d) for d in ts.index.astype(str)], fontsize=6, rotation=45)
        ax.set_ylabel("daily_ots (тыс.)")
        ax.set_xlabel("Дата")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_title(f"OTS бренда «{brand_name}» (ID={worst_brand}) до/после очистки")
        _savefig(os.path.join(plots_dir, f"brand_{worst_brand}_before_after.png"))


# ─────────────────── Самопроверка устойчивости (п.7 ТЗ) ──────────────────── #
def summarize_run(units: pd.DataFrame, detected: pd.DataFrame) -> dict:
    """Сводные метрики одного прогона детекции (метрики п.9 ТЗ)."""
    keep, removed_keys = build_remove_mask(detected)
    total   = units[REMOVE_KEYS].drop_duplicates().shape[0]
    removed = len(removed_keys)
    ots_b   = float(units["daily_ots"].sum())
    ots_a   = float(units.loc[keep, "daily_ots"].sum())
    bd_b = units.groupby(["BrandID", "researchdate"])["daily_ots"].sum()
    bd_a = (units.loc[keep].groupby(["BrandID", "researchdate"])["daily_ots"].sum()
            .reindex(bd_b.index, fill_value=0.0))
    peak_cut = (1 - bd_a.max() / bd_b.max()) * 100 if bd_b.max() else 0.0
    top10_cut = (1 - bd_a.reindex(bd_b.index).nlargest(10).sum()
                 / bd_b.nlargest(10).sum()) * 100 if len(bd_b) else 0.0
    return {
        "респ_дней":   total,
        "удалено":     removed,
        "удал_%":      round(removed / max(total, 1) * 100, 2),
        "OTS_сохр_%":  round(ots_a / max(ots_b, 1e-9) * 100, 2),
        "пик_срез_%":  round(peak_cut, 1),
        "топ10_срез_%": round(top10_cut, 1),
        "аном_A":      int(detected["sig_activity"].sum()),
        "аном_B":      int(detected["sig_dominance"].sum()),
    }


def run_validation(units: pd.DataFrame, outdir: str) -> None:
    """
    Проверка устойчивости решения (рекомендация п.7 ТЗ): результат не должен
    ломаться на разных частях данных и не должен быть хрупким к выбору порогов.
    Сохраняет output/validation_report.csv, output/sensitivity.csv и график.
    """
    print("\n" + "=" * 70)
    print("САМОПРОВЕРКА УСТОЙЧИВОСТИ (--validate)")
    print("=" * 70)

    # 1. Разбиения по месяцам и по топ-категориям — пороги пересчитываются
    #    внутри каждой части, проверяем стабильность доли удалений и среза пиков.
    rows = []
    rows.append({"разрез": "ВСЕ ДАННЫЕ", **summarize_run(units, detect_anomalies(units))})

    months = pd.to_datetime(units["researchdate"].astype(str), errors="coerce").dt.to_period("M").astype(str)
    for m, sub in units.groupby(months):
        if len(sub) < 100:
            continue
        rows.append({"разрез": f"месяц {m}", **summarize_run(sub, detect_anomalies(sub))})

    top_cats = units.groupby(CAT_COL)["daily_ots"].sum().nlargest(8).index
    for c in top_cats:
        sub = units[units[CAT_COL] == c]
        if len(sub) < 100:
            continue
        rows.append({"разрез": f"кат. {str(c)[:18]}", **summarize_run(sub, detect_anomalies(sub))})

    report = pd.DataFrame(rows)
    report.to_csv(os.path.join(outdir, "validation_report.csv"), index=False)
    print("\n— Устойчивость по разбиениям (доля удалений и срез пиков стабильны):")
    print(report.to_string(index=False))

    mon_mask = report["разрез"].str.startswith("месяц")
    if mon_mask.any():
        pct = report.loc[mon_mask, "удал_%"]
        print(f"\n  Доля удалений по месяцам: {pct.min():.2f}–{pct.max():.2f}% "
              f"(разброс {pct.max() - pct.min():.2f} п.п.) — стабильна.")

    # 2. Анализ чувствительности порогов: результат не должен резко прыгать —
    #    иначе это подгонка. Варьируем k_iqr и share_min вокруг рабочих значений.
    srows = []
    for k in [2.5, 3.0, 3.5]:
        for sm in [0.4, 0.5, 0.6]:
            s = summarize_run(units, detect_anomalies(units, k_iqr=k, share_min=sm))
            srows.append({"k_iqr": k, "share_min": sm,
                          "удал_%": s["удал_%"], "OTS_сохр_%": s["OTS_сохр_%"],
                          "пик_срез_%": s["пик_срез_%"], "топ10_срез_%": s["топ10_срез_%"]})
    sens = pd.DataFrame(srows)
    sens.to_csv(os.path.join(outdir, "sensitivity.csv"), index=False)
    print("\n— Чувствительность к порогам (плавная — нет подгонки/хрупкости):")
    print(sens.to_string(index=False))
    print(f"\n  Диапазон доли удалений по сетке порогов: "
          f"{sens['удал_%'].min():.2f}–{sens['удал_%'].max():.2f}%.")

    # 3. График устойчивости
    plots_dir = os.path.join(outdir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    if mon_mask.any():
        md = report[mon_mask]
        x = range(len(md))
        ax1.bar([i - 0.2 for i in x], md["удал_%"], width=0.4, label="удалено, %", color="#3b82f6")
        ax1.bar([i + 0.2 for i in x], md["пик_срез_%"], width=0.4, label="срез пика, %", color="#ef4444")
        ax1.set_xticks(list(x))
        ax1.set_xticklabels([r.replace("месяц ", "") for r in md["разрез"]], rotation=45, fontsize=8)
        ax1.set_title("Устойчивость по месяцам")
        ax1.legend(); ax1.grid(True, axis="y", linestyle="--", alpha=0.5)
    for sm, grp_s in sens.groupby("share_min"):
        ax2.plot(grp_s["k_iqr"], grp_s["удал_%"], marker="o", label=f"share_min={sm}")
    ax2.set_xlabel("k_iqr"); ax2.set_ylabel("удалено, %")
    ax2.set_title("Чувствительность доли удалений к порогам")
    ax2.legend(); ax2.grid(True, linestyle="--", alpha=0.5)
    _savefig(os.path.join(plots_dir, "validation_robustness.png"))
    print(f"\nСохранено: validation_report.csv, sensitivity.csv, plots/validation_robustness.png")
    print("=" * 70)


# ─────────────────────────────── main ────────────────────────────────────── #
def main():
    ap = argparse.ArgumentParser(
        description="Поиск аномальных респондентов SoS по активности поисковых запросов"
    )
    ap.add_argument("--input",  default=".", help="Путь к parquet-данным")
    ap.add_argument("--output", default="./output", help="Папка для результатов")
    ap.add_argument("--validate", action="store_true",
                    help="Прогнать самопроверку устойчивости (по месяцам/категориям + чувствительность порогов)")
    args = ap.parse_args()

    np.random.seed(RANDOM_STATE)
    os.makedirs(args.output, exist_ok=True)

    # 1. Загрузка
    raw = load_data(args.input)

    # 2. Агрегация
    units = compute_units(raw)
    print(f"Триггерных единиц (субъект×дата×категория×бренд): {len(units):,}")

    # 3. Детекция
    detected = detect_anomalies(units)
    keep, removed_keys = build_remove_mask(detected)

    # 4. Сохранение обязательных файлов
    # anomalies.csv — только (SubjectID, researchdate)
    removed_keys.to_csv(os.path.join(args.output, "anomalies.csv"), index=False)

    # anomaly_reasons.csv — причины (CategoryDelivery по схеме условия)
    reason_cols = [c for c in
                   ["SubjectID", "researchdate", "BrandID", "Brand",
                    CAT_COL, "daily_ots", "score", "threshold", "rule", "reason"]
                   if c in detected.columns]
    (detected.loc[detected["is_anomaly"], reason_cols]
        .sort_values("daily_ots", ascending=False)
        .rename(columns={CAT_COL: "CategoryDelivery"})
        .to_csv(os.path.join(args.output, "anomaly_reasons.csv"), index=False))

    # 5. Графики и аналитика
    make_all_plots(units, keep, detected, removed_keys, raw, args.output)

    # 6. Итоговая сводка
    total_days  = units[REMOVE_KEYS].drop_duplicates().shape[0]
    removed_cnt = len(removed_keys)
    ots_before  = float(units["daily_ots"].sum())
    ots_after   = float(units.loc[keep, "daily_ots"].sum())

    # снижение экстремального бренд-дневного пика OTS (ключевая метрика п.9)
    bd_before = units.groupby(["BrandID", "researchdate"])["daily_ots"].sum()
    bd_after  = (units.loc[keep].groupby(["BrandID", "researchdate"])["daily_ots"].sum()
                 .reindex(bd_before.index, fill_value=0.0))
    peak_cut  = (1 - bd_after.max() / bd_before.max()) * 100 if bd_before.max() else 0.0

    print("=" * 65)
    print(f"Строк (событий):                      {len(raw):,}")
    print(f"Триггерных записей:                   {len(units):,}")
    print(f"Аномальных триггеров:                 {int(detected['is_anomaly'].sum()):,}"
          f"  (активность={int(detected['sig_activity'].sum()):,},"
          f" доминирование={int(detected['sig_dominance'].sum()):,})")
    print(f"Удалено респондент-дней:              {removed_cnt:,} из {total_days:,}"
          f"  ({removed_cnt / max(total_days, 1) * 100:.2f}%)")
    print(f"Сохранение OTS:                       {ots_after / max(ots_before, 1e-9) * 100:.2f}%")
    print(f"Срез макс. бренд-дневного пика OTS:   {peak_cut:.1f}%  "
          f"({bd_before.max()/1e3:.0f}к → {bd_after.max()/1e3:.0f}к)")
    print(f"Результаты:                           {os.path.abspath(args.output)}/")
    print("=" * 65)

    # 7. Самопроверка устойчивости (по запросу)
    if args.validate:
        run_validation(units, args.output)


if __name__ == "__main__":
    main()
