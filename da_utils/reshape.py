"""Jadvallarni birlashtirish va qayta shakllantirish (Concat, Merge, Pivot, Melt)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd


def safe_concat(
    frames: Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame],
    source_col: str | None = None,
    axis: int = 0,
) -> pd.DataFrame:
    """Jadvallarni xavfsiz birlashtiradi (takroriy indekssiz, ixtiyoriy manba ustuni bilan).

    Agar `frames` lug'at (`{'Yanvar': df1, 'Fevral': df2}`) bo'lsa va `source_col` berilsa,
    har bir qatorga manba nomi yozilgan ustun qo'shiladi.
    """
    if isinstance(frames, Mapping):
        prepared = []
        for label, frame in frames.items():
            part = frame.copy()
            if source_col is not None and axis == 0:
                part[source_col] = label
            prepared.append(part)
        return pd.concat(prepared, axis=axis, ignore_index=(axis == 0))

    return pd.concat([f.copy() for f in frames], axis=axis, ignore_index=(axis == 0))


def audited_merge(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: str | Sequence[str] | None = None,
    left_on: str | Sequence[str] | None = None,
    right_on: str | Sequence[str] | None = None,
    how: str = "left",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """`pd.merge` bajaradi va birlashtirish sifati haqida audit hisobotini qaytaradi.

    Qatorlar soni o'zgarganini, mos tushmagan kalitlarni (`left_only`, `right_only`, `both`)
    darhol ko'rsatadi.
    """
    merged = pd.merge(
        left,
        right,
        on=on,
        left_on=left_on,
        right_on=right_on,
        how=how,
        indicator="_merge_audit",
    )
    counts = merged["_merge_audit"].value_counts().to_dict()
    audit = {
        "how": how,
        "left_rows": len(left),
        "right_rows": len(right),
        "result_rows": len(merged),
        "both": int(counts.get("both", 0)),
        "left_only": int(counts.get("left_only", 0)),
        "right_only": int(counts.get("right_only", 0)),
        "row_expansion_ratio": round(len(merged) / len(left), 3) if len(left) else 0.0,
    }
    return merged.drop(columns=["_merge_audit"]), audit


def wide_to_long(
    df: pd.DataFrame,
    id_vars: str | Sequence[str] | None = None,
    value_vars: Sequence[str] | None = None,
    var_name: str = "ozgaruvchi",
    value_name: str = "qiymat",
) -> pd.DataFrame:
    """Keng (wide) jadvalni seaborn/groupby uchun qulay uzun (tidy/long) shaklga o'tkazadi."""
    return df.melt(
        id_vars=id_vars,
        value_vars=value_vars,
        var_name=var_name,
        value_name=value_name,
    )


def pivot_summary(
    df: pd.DataFrame,
    index: str | Sequence[str],
    columns: str | Sequence[str],
    values: str,
    aggfunc: str = "sum",
    margins: bool = False,
    fill_value: float | None = None,
) -> pd.DataFrame:
    """Xulosaviy pivot_table jadvalini qulay parametrlar bilan yaratadi."""
    return df.pivot_table(
        index=index,
        columns=columns,
        values=values,
        aggfunc=aggfunc,
        margins=margins,
        fill_value=fill_value,
    )
