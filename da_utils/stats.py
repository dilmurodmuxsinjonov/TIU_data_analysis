"""Tavsifiy statistika, Z-score, CV va korrelyatsiya tahlili (Statistics utilities)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def summary_stats(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
    percentiles: Sequence[float] = (0.25, 0.5, 0.75, 0.9, 0.95),
) -> pd.DataFrame:
    """Sonli ustunlar uchun kengaytirilgan statistika: mean, median, std, CV, IQR, skew va percentillar."""
    target = df[list(columns)] if columns is not None else df.select_dtypes(include="number")
    if target.empty:
        raise ValueError("Statistika hisoblash uchun sonli ustun topilmadi")

    rows = []
    for col in target.columns:
        s = target[col].dropna()
        mean_v = float(s.mean()) if len(s) else np.nan
        std_v = float(s.std(ddof=1)) if len(s) > 1 else np.nan
        q1 = float(s.quantile(0.25)) if len(s) else np.nan
        q3 = float(s.quantile(0.75)) if len(s) else np.nan
        row = {
            "ustun": col,
            "count": int(len(s)),
            "mean": round(mean_v, 3),
            "median": round(float(s.median()), 3) if len(s) else np.nan,
            "std": round(std_v, 3) if not np.isnan(std_v) else np.nan,
            "cv": round(std_v / mean_v, 3) if mean_v and not np.isnan(std_v) else np.nan,
            "iqr": round(q3 - q1, 3),
            "skew": round(float(s.skew()), 3) if len(s) > 2 else np.nan,
            "min": round(float(s.min()), 3) if len(s) else np.nan,
            "max": round(float(s.max()), 3) if len(s) else np.nan,
        }
        for p in percentiles:
            row[f"p{int(round(p * 100))}"] = round(float(s.quantile(p)), 3) if len(s) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("ustun")


def z_scores(series: pd.Series, ddof: int = 1) -> pd.Series:
    """Standartlashtirilgan z-ballarni hisoblaydi: (x - mean) / std."""
    std = series.std(ddof=ddof)
    if std == 0 or pd.isna(std):
        return pd.Series(0.0, index=series.index, dtype=float)
    return (series - series.mean()) / std


def coefficient_of_variation(df: pd.DataFrame, columns: Sequence[str] | None = None) -> pd.Series:
    """Har xil birlikdagi ustunlarning nisbiy tarqoqligini (CV = std / mean) solishtiradi."""
    target = df[list(columns)] if columns is not None else df.select_dtypes(include="number")
    return (target.std(ddof=1) / target.mean()).sort_values(ascending=False)


def top_correlations(
    df: pd.DataFrame,
    method: str = "pearson",
    top_n: int = 10,
) -> pd.DataFrame:
    """Sonli ustunlar orasidagi eng kuchli korrelyatsiya juftliklarini (mutlaq qiymat bo'yicha) qaytaradi."""
    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError("method faqat 'pearson', 'spearman' yoki 'kendall' bo'lishi kerak")

    num = df.select_dtypes(include="number")
    corr = num.corr(method=method)
    upper_mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pairs = (
        corr.where(upper_mask)
        .stack()
        .reset_index()
    )
    pairs.columns = ["ustun_1", "ustun_2", "korrelyatsiya"]
    pairs["abs_r"] = pairs["korrelyatsiya"].abs()
    return (
        pairs.sort_values("abs_r", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def compare_pearson_spearman(df: pd.DataFrame, col_x: str, col_y: str) -> dict[str, float]:
    """Ikki ustun uchun Pearson va Spearman korrelyatsiyasini yonma-yon hisoblaydi (outlier sezgirligini tekshirish)."""
    pearson = float(df[col_x].corr(df[col_y], method="pearson"))
    spearman = float(df[col_x].corr(df[col_y], method="spearman"))
    return {
        "pearson": round(pearson, 4),
        "spearman": round(spearman, 4),
        "farq_abs": round(abs(pearson - spearman), 4),
    }


def group_rate_table(
    df: pd.DataFrame,
    group_col: str,
    flag_col: str,
) -> pd.DataFrame:
    """Har bir guruhda hajm (`soni`) va binar belgi ulushini (`ulush_foiz`) hisoblaydi."""
    return (
        df.groupby(group_col, observed=False)[flag_col]
        .agg(soni="count", ulush_foiz=lambda s: round(float(s.mean() * 100), 2))
        .sort_values("ulush_foiz", ascending=False)
    )
