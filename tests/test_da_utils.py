"""da_utils paketi uchun unit testlar (cleaning, reshape, stats, viz, ml)."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import da_utils as du


def test_cleaning_pipeline_and_outliers() -> None:
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "shahar": [" toshkent ", "SAMARQAND", "toshkent", "Buxoro", None, "toshkent"],
            "narx": ["10 000 so'm", "12,000", "11 500", "10 500", "noma'lum", "95 000 so'm"],
            "yosh": [20, 22, 21, 23, np.nan, -5],
        }
    )

    rep = du.tozalik_hisoboti(df, id_col="id", verbose=False)
    assert rep.shape[0] == 4
    assert int(rep.loc[rep["ustun"] == "yosh", "bosh_soni"].iloc[0]) == 1

    cleaned = du.clean_text_columns(df, columns=["shahar"], case="title")
    assert cleaned.loc[0, "shahar"] == "Toshkent"
    assert cleaned.loc[1, "shahar"] == "Samarqand"

    cleaned["narx"] = du.parse_numeric_column(cleaned["narx"])
    assert pd.isna(cleaned.loc[4, "narx"])
    assert cleaned.loc[0, "narx"] == 10000.0

    filled = du.fill_missing_smart(cleaned, numeric_strategy="median", add_indicator=True)
    assert filled["narx"].isna().sum() == 0
    assert filled["shahar"].isna().sum() == 0
    assert bool(filled.loc[4, "narx_bosh_edi"]) is True

    flagged, bounds = du.flag_outliers_iqr(filled, "narx")
    assert bounds.outlier_count >= 1
    assert bool(flagged.loc[5, "narx_outlier"]) is True

    rules = {"manfiy_yosh": lambda d: d["yosh"] < 0}
    cons = du.validate_consistency(filled, rules)
    assert int(cons.loc[0, "buzilgan_soni"]) == 1


def test_reshape_helpers() -> None:
    d1 = pd.DataFrame({"mahsulot": ["Non", "Sut"], "soni": [10, 5]})
    d2 = pd.DataFrame({"mahsulot": ["Non", "Tuxum"], "soni": [8, 20]})
    comb = du.safe_concat({"Yanvar": d1, "Fevral": d2}, source_col="oy")
    assert comb.shape == (4, 3)
    assert list(comb.index) == [0, 1, 2, 3]

    prices = pd.DataFrame({"mahsulot": ["Non", "Sut"], "narx": [4000, 12000]})
    merged, audit = du.audited_merge(comb, prices, on="mahsulot", how="left")
    assert len(merged) == 4
    assert audit["both"] == 3
    assert audit["left_only"] == 1

    piv = du.pivot_summary(comb, index="mahsulot", columns="oy", values="soni", aggfunc="sum", fill_value=0)
    assert piv.loc["Non", "Yanvar"] == 10

    wide = pd.DataFrame({"ism": ["Ali", "Vali"], "math": [80, 90], "fiz": [70, 85]})
    long = du.wide_to_long(wide, id_vars="ism", var_name="fan", value_name="ball")
    assert long.shape == (4, 3)


def test_stats_helpers() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "y": [10, 20, 30, 40, 50, 60, 70, 80, 90, 900],
            "guruh": ["A", "A", "A", "A", "A", "B", "B", "B", "B", "B"],
            "flag": [1, 1, 0, 1, 0, 0, 0, 1, 0, 0],
        }
    )
    st = du.summary_stats(df, columns=["x", "y"])
    assert "cv" in st.columns and "skew" in st.columns and "p95" in st.columns

    zs = du.z_scores(df["x"])
    assert abs(float(zs.mean())) < 1e-9

    cv = du.coefficient_of_variation(df, columns=["x", "y"])
    assert cv.index[0] == "y"

    comp = du.compare_pearson_spearman(df, "x", "y")
    assert comp["spearman"] == 1.0
    assert comp["pearson"] < comp["spearman"]

    top_c = du.top_correlations(df[["x", "y"]], top_n=1)
    assert len(top_c) == 1

    rates = du.group_rate_table(df, "guruh", "flag")
    assert rates.loc["A", "ulush_foiz"] == 60.0
    assert rates.loc["B", "ulush_foiz"] == 20.0


def test_viz_helpers() -> None:
    du.apply_default_style()
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "a": rng.normal(50, 10, 40),
            "b": rng.normal(100, 15, 40),
            "cat": rng.choice(["A", "B", "C"], 40),
        }
    )
    fig1, _ = du.plot_distribution(df, "a")
    fig2, _ = du.plot_ranked_barh(df["cat"].value_counts())
    fig3, _ = du.plot_corr_heatmap(df, columns=["a", "b"])
    fig4, _ = du.plot_regression(df, "a", "b")
    fig5, _ = du.plot_group_comparison(df, "cat", "a", kind="violin")
    for f in (fig1, fig2, fig3, fig4, fig5):
        plt.close(f)


def test_ml_baselines() -> None:
    rng = np.random.default_rng(42)
    n = 120
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(5, 2, n)
    cat = rng.choice(["Toshkent", "Samarqand", "Buxoro"], n)
    y_reg = 3.0 * x1 - 1.5 * x2 + (cat == "Toshkent").astype(float) * 2 + rng.normal(0, 0.5, n)
    y_cls = (y_reg > np.median(y_reg)).astype(int)

    df_reg = pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "target": y_reg})
    df_reg.loc[0, "x1"] = np.nan
    reg_res, reg_models = du.evaluate_regression_baselines(df_reg, target_col="target")
    assert set(reg_res["model"]) == {"LinearRegression", "Ridge", "RandomForestRegressor"}
    assert reg_res.loc[0, "R2"] > 0.85
    assert "Ridge" in reg_models

    df_cls = pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "target": y_cls})
    cls_res, cls_models = du.evaluate_classification_baselines(df_cls, target_col="target")
    assert set(cls_res["model"]) == {"LogisticRegression", "RandomForestClassifier"}
    assert cls_res.loc[0, "Accuracy"] > 0.75
    assert "LogisticRegression" in cls_models
