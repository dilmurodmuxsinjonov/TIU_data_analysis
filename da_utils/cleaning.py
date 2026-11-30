"""Ma'lumotlarni tozalash va sifat diagnostikasi (Data Cleaning utilities)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class OutlierBounds:
    """IQR usuli bilan hisoblangan outlier chegaralari."""

    q1: float
    q3: float
    iqr: float
    lower: float
    upper: float
    outlier_count: int


def _validate_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError(f"Jadvalda quyidagi ustunlar topilmadi: {missing}")


def tozalik_hisoboti(
    df: pd.DataFrame,
    id_col: str | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Har bir ustun bo'yicha to'liq sifat diagnostikasi jadvalini qaytaradi.

    Qator/ustun soni, turlar, bo'sh qiymatlar (soni va foizi), noyob qiymatlar,
    hamda sonli ustunlar uchun min/max qiymatlarni umumlashtiradi.
    """
    n_rows = len(df)
    rows: list[dict[str, Any]] = []

    for col in df.columns:
        s = df[col]
        na_count = int(s.isna().sum())
        na_pct = round((na_count / n_rows) * 100, 2) if n_rows else 0.0
        is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        rows.append(
            {
                "ustun": col,
                "tip": str(s.dtype),
                "bosh_soni": na_count,
                "bosh_foiz": na_pct,
                "noyob_soni": int(s.nunique(dropna=True)),
                "min": s.min() if is_num and s.notna().any() else None,
                "max": s.max() if is_num and s.notna().any() else None,
            }
        )

    report = pd.DataFrame(rows)
    if verbose:
        print(f"Jadval o'lchami: {df.shape[0]} qator x {df.shape[1]} ustun")
        print(f"Jami bo'sh kataklar: {int(df.isna().sum().sum())}")
        print(f"To'liq dublikat qatorlar: {int(df.duplicated().sum())}")
        if id_col is not None:
            _validate_columns(df, [id_col])
            print(f"'{id_col}' bo'yicha dublikatlar: {int(df.duplicated(subset=[id_col]).sum())}")
    return report


def clean_text_columns(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
    case: str | None = None,
) -> pd.DataFrame:
    """Matn ustunlaridagi ortiqcha bo'shliqlarni tozalaydi va harf registrini birlashtiradi.

    Args:
        df: Kiruvchi DataFrame (asl nusxa o'zgarmaydi).
        columns: Tozalanadigan ustunlar. None bo'lsa barcha matn ustunlari olinadi.
        case: 'lower', 'upper', 'title' yoki None (registr o'zgarmaydi).
    """
    valid_cases = {None, "lower", "upper", "title"}
    if case not in valid_cases:
        raise ValueError(f"case faqat {valid_cases} dan biri bo'lishi kerak")

    out = df.copy()
    target_cols = (
        list(columns)
        if columns is not None
        else list(out.select_dtypes(include=["object", "string"]).columns)
    )
    _validate_columns(out, target_cols)

    for col in target_cols:
        cleaned = out[col].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        if case == "lower":
            cleaned = cleaned.str.lower()
        elif case == "upper":
            cleaned = cleaned.str.upper()
        elif case == "title":
            cleaned = cleaned.str.title()
        out[col] = cleaned
    return out


def parse_numeric_column(
    series: pd.Series,
    strip_tokens: Sequence[str] = ("so'm", "som", "$", ",", " "),
) -> pd.Series:
    """Aralash matnli son ustunini (masalan, '12 000 so'm') float sonlarga o'giradi."""
    s = series.astype("string")
    for token in strip_tokens:
        s = s.str.replace(token, "", regex=False)
    return pd.to_numeric(s.str.strip(), errors="coerce")


def fill_missing_smart(
    df: pd.DataFrame,
    numeric_strategy: str = "median",
    categorical_fill: str = "Noma'lum",
    group_by: str | None = None,
    add_indicator: bool = False,
) -> pd.DataFrame:
    """Bo'sh qiymatlarni sonli (median/mean, ixtiyoriy guruh bo'yicha) va matnli ustunlar uchun to'ldiradi."""
    if numeric_strategy not in {"median", "mean"}:
        raise ValueError("numeric_strategy faqat 'median' yoki 'mean' bo'lishi kerak")

    out = df.copy()
    if group_by is not None:
        _validate_columns(out, [group_by])

    for col in list(out.columns):
        if not out[col].isna().any() or col == group_by:
            continue
        if add_indicator:
            out[f"{col}_bosh_edi"] = out[col].isna()

        if pd.api.types.is_numeric_dtype(out[col]) and not pd.api.types.is_bool_dtype(out[col]):
            if group_by is not None:
                group_vals = out.groupby(group_by)[col].transform(numeric_strategy)
                out[col] = out[col].fillna(group_vals)
            fallback = out[col].median() if numeric_strategy == "median" else out[col].mean()
            out[col] = out[col].fillna(fallback)
        else:
            out[col] = out[col].fillna(categorical_fill)
    return out


def detect_outliers_iqr(
    series: pd.Series,
    factor: float = 1.5,
) -> tuple[pd.Series, OutlierBounds]:
    """IQR (Tukey) usuli bilan outlierlarni aniqlaydi va boolean mask + chegaralarni qaytaradi."""
    clean = pd.to_numeric(series, errors="coerce")
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    mask = (clean < lower) | (clean > upper)
    bounds = OutlierBounds(
        q1=q1,
        q3=q3,
        iqr=iqr,
        lower=lower,
        upper=upper,
        outlier_count=int(mask.sum()),
    )
    return mask.fillna(False), bounds


def flag_outliers_iqr(
    df: pd.DataFrame,
    column: str,
    factor: float = 1.5,
    flag_col: str | None = None,
) -> tuple[pd.DataFrame, OutlierBounds]:
    """Outlierlarni o'chirmasdan alohida boolean ustun bilan belgilaydi."""
    _validate_columns(df, [column])
    out = df.copy()
    mask, bounds = detect_outliers_iqr(out[column], factor=factor)
    out[flag_col or f"{column}_outlier"] = mask
    return out, bounds


def validate_consistency(
    df: pd.DataFrame,
    rules: dict[str, Callable[[pd.DataFrame], pd.Series]],
) -> pd.DataFrame:
    """Mantiqiy konsistentlik qoidalarini tekshiradi.

    Har bir qoida funksiyasi `True` bo'lsa qoida BUZILGAN qatorlarni bildiruvchi boolean Series qaytarishi kerak.
    """
    summary = []
    for name, check_fn in rules.items():
        violated = check_fn(df).fillna(False).astype(bool)
        count = int(violated.sum())
        summary.append(
            {
                "qoida": name,
                "buzilgan_soni": count,
                "ulush_foiz": round((count / len(df)) * 100, 2) if len(df) else 0.0,
                "indekslar_namuna": list(df.index[violated][:5]),
            }
        )
    return pd.DataFrame(summary)
