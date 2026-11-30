"""TIU Data Analysis — Jupyter uchun qayta ishlatiladigan tayyor funksiyalar kutubxonasi.

Foydalanish:
    import da_utils as du
    du.apply_default_style()
    du.tozalik_hisoboti(df)
"""

from da_utils.cleaning import (
    OutlierBounds,
    clean_text_columns,
    detect_outliers_iqr,
    fill_missing_smart,
    flag_outliers_iqr,
    parse_numeric_column,
    tozalik_hisoboti,
    validate_consistency,
)
from da_utils.ml import (
    build_preprocessor,
    evaluate_classification_baselines,
    evaluate_regression_baselines,
)
from da_utils.reshape import (
    audited_merge,
    pivot_summary,
    safe_concat,
    wide_to_long,
)
from da_utils.stats import (
    coefficient_of_variation,
    compare_pearson_spearman,
    group_rate_table,
    summary_stats,
    top_correlations,
    z_scores,
)
from da_utils.viz import (
    apply_default_style,
    plot_corr_heatmap,
    plot_distribution,
    plot_group_comparison,
    plot_ranked_barh,
    plot_regression,
)

__all__ = [
    "OutlierBounds",
    "tozalik_hisoboti",
    "clean_text_columns",
    "parse_numeric_column",
    "fill_missing_smart",
    "detect_outliers_iqr",
    "flag_outliers_iqr",
    "validate_consistency",
    "safe_concat",
    "audited_merge",
    "wide_to_long",
    "pivot_summary",
    "summary_stats",
    "z_scores",
    "coefficient_of_variation",
    "top_correlations",
    "compare_pearson_spearman",
    "group_rate_table",
    "apply_default_style",
    "plot_distribution",
    "plot_ranked_barh",
    "plot_corr_heatmap",
    "plot_regression",
    "plot_group_comparison",
    "build_preprocessor",
    "evaluate_regression_baselines",
    "evaluate_classification_baselines",
]
