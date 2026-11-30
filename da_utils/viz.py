"""Matplotlib va Seaborn uchun tayyor grafik shablonlari (Visualization templates)."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def apply_default_style() -> None:
    """Barcha grafiklar uchun toza va o'qilishi oson uslubni yoqadi."""
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.figsize"] = (8, 4.5)
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.titleweight"] = "bold"


def plot_distribution(
    df: pd.DataFrame,
    column: str,
    bins: int = 20,
    title: str | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Bitta sonli ustun uchun yonma-yon Histogram+KDE va Boxplot chizadi."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    sns.histplot(data=df, x=column, bins=bins, kde=True, color="steelblue", ax=axes[0])
    axes[0].axvline(df[column].mean(), color="crimson", ls="--", lw=1.5, label=f"Mean: {df[column].mean():.2f}")
    axes[0].axvline(df[column].median(), color="darkgreen", ls="-", lw=1.5, label=f"Median: {df[column].median():.2f}")
    axes[0].set_title(title or f"{column} taqsimoti")
    axes[0].legend(fontsize=9)

    sns.boxplot(x=df[column], color="lightsteelblue", ax=axes[1])
    axes[1].set_title(f"{column} — Boxplot (outlierlar)")
    fig.tight_layout()
    return fig, axes


def plot_ranked_barh(
    series: pd.Series,
    title: str = "Kategoriyalar reytingi",
    xlabel: str = "Qiymat",
    highlight_top: bool = True,
) -> tuple[plt.Figure, plt.Axes]:
    """Saralangan gorizontal bar chart (yetakchini rang bilan ajratib, raqam yozadi)."""
    s = series.sort_values(ascending=True)
    colors = ["lightsteelblue"] * len(s)
    if highlight_top and len(colors) > 0:
        colors[-1] = "orangered"

    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.45 * len(s) + 1.2)))
    bars = ax.barh(s.index.astype(str), s.values, color=colors)
    ax.bar_label(bars, padding=4, fmt="%.1f" if np.issubdtype(s.dtype, np.floating) else "%d")
    ax.set_xlim(0, float(s.max()) * 1.15 if len(s) and float(s.max()) > 0 else 1.0)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    fig.tight_layout()
    return fig, ax


def plot_corr_heatmap(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
    method: str = "pearson",
    title: str = "Korrelyatsiya matritsasi",
) -> tuple[plt.Figure, plt.Axes]:
    """Takroriy yuqori uchburchagi yashirilgan, ikki tomonlama palitrali (RdBu_r) heatmap."""
    target = df[list(columns)] if columns is not None else df.select_dtypes(include="number")
    corr = target.corr(method=method)
    mask = np.triu(np.ones_like(corr, dtype=bool))

    size = max(5.5, 0.85 * len(corr.columns) + 2.0)
    fig, ax = plt.subplots(figsize=(size, size * 0.82))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax,
    )
    ax.set_title(title)
    fig.tight_layout()
    return fig, ax


def plot_regression(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Regressiya chizig'i va Pearson korrelyatsiyasi bilan scatter/regplot chizadi."""
    r = float(df[x].corr(df[y]))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.regplot(
        data=df,
        x=x,
        y=y,
        scatter_kws={"alpha": 0.35, "s": 25},
        line_kws={"color": "crimson", "lw": 2},
        ax=ax,
    )
    ax.set_title(title or f"{x} vs {y} (r = {r:.2f})")
    fig.tight_layout()
    return fig, ax


def plot_group_comparison(
    df: pd.DataFrame,
    cat_col: str,
    num_col: str,
    kind: str = "violin",
    title: str | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Kategoriyalar bo'yicha sonli o'zgaruvchini taqqoslash (violin / box / bar / point)."""
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    if kind == "violin":
        sns.violinplot(data=df, x=cat_col, y=num_col, inner="quart", cut=0, color="lightsteelblue", ax=ax)
    elif kind == "box":
        sns.boxplot(data=df, x=cat_col, y=num_col, color="lightsteelblue", ax=ax)
    elif kind == "bar":
        sns.barplot(data=df, x=cat_col, y=num_col, errorbar=("ci", 95), capsize=0.15, color="coral", ax=ax)
    elif kind == "point":
        sns.pointplot(data=df, x=cat_col, y=num_col, errorbar=("ci", 95), capsize=0.15, ax=ax)
    else:
        raise ValueError("kind faqat 'violin', 'box', 'bar' yoki 'point' bo'lishi kerak")

    ax.set_title(title or f"{cat_col} bo'yicha {num_col} ({kind})")
    fig.tight_layout()
    return fig, ax
