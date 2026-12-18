# TIU Data Analysis — Barcha Amaliy Topshiriqlar (Sana Bo'yicha)

Ushbu repozitoriy **Tashkent International University (TIU)** — *Data Analysis* kursi doirasida ustoz ([sarvarbek-zafar/TIU_data_analysis](https://github.com/sarvarbek-zafar/TIU_data_analysis)) tomonidan berilgan barcha amaliy topshiriqlar va oraliq nazoratning to'liq bajarilgan, ishga tushirilgan (`executed`) versiyalarini o'z ichiga oladi.

Barcha papkalar topshiriq berilgan **sana ketma-ketligida** tartiblangan.

## 1–4 Mavzular: Ma'ruza kodlari va Uy vazifalari (Alohida belgilangan)

Har bir mavzu bo'yicha **ma'ruza ichidagi barcha amaliy kodlar** hamda **uy vazifalari** alohida Colab-mos va bajarilgan (`executed`) notebooklarda jamlangan:

| Mavzu | Nomi | Ichidagi kodlar va topshiriqlar | GitHub Notebook | Google Colab |
|---:|---|---|---|---|
| **1-mavzu** | **Ma'lumotlar tahliliga kirish** | SQL vs Pandas (`sqlite3`), ma'lumot turlari, Git/GitHub, `.gitignore`, loyiha tuzilishi, DIKW & 4 bosqichli tahlil | [`01_kirish_uy_vazifasi.ipynb`](./00_1_2026-09-07_maruza_01_kirish/01_kirish_uy_vazifasi.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dilmurodmuxsinjonov/TIU_data_analysis/blob/main/00_1_2026-09-07_maruza_01_kirish/01_kirish_uy_vazifasi.ipynb) |
| **2-mavzu** | **NumPy asoslari** | Python vs NumPy tezlik, `ndarray`, `arange`/`linspace`, broadcasting, slicing (view vs copy), boolean/fancy indexing, `np.where`, `axis`, `10×5` ballar, 1000×500 Random Walk | [`02_numpy_uy_vazifasi.ipynb`](./00_2_2026-09-14_maruza_02_numpy/02_numpy_uy_vazifasi.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dilmurodmuxsinjonov/TIU_data_analysis/blob/main/00_2_2026-09-14_maruza_02_numpy/02_numpy_uy_vazifasi.ipynb) |
| **3-mavzu** | **Pandas asoslari** | `Series` & indeks moslashtirish, `DataFrame`, `info`/`describe`, `loc`/`iloc`, `query()`, `rename`/`drop`/`sort_values`, savdo mini-tahlili, Kitoblar katalogi | [`03_pandas_uy_vazifasi.ipynb`](./00_3_2026-09-18_maruza_03_pandas/03_pandas_uy_vazifasi.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dilmurodmuxsinjonov/TIU_data_analysis/blob/main/00_3_2026-09-18_maruza_03_pandas/03_pandas_uy_vazifasi.ipynb) |
| **4-mavzu** | **Ma'lumotlarni yuklash va formatlar** | `read_csv` (`sep=';'`, `usecols`, `dtype`), `ExcelWriter`/`sheet_name=None`, `json_normalize`, `read_sql`/`to_sql`, CSV/Excel/JSON/Parquet taqqoslash, CBU API (`utf-8-sig`), `500k` chunking + xotira | [`04_yuklash_formatlar_uy_vazifasi.ipynb`](./00_4_2026-09-27_maruza_04_yuklash/04_yuklash_formatlar_uy_vazifasi.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dilmurodmuxsinjonov/TIU_data_analysis/blob/main/00_4_2026-09-27_maruza_04_yuklash/04_yuklash_formatlar_uy_vazifasi.ipynb) |

## Topshiriqlar ro'yxati

| # | Sana | Mavzu | Notebook | Holat |
|---:|---|---|---|---|
| 1 | `2026-10-16` | **5-amaliyot:** Ma'lumotlarni tozalash va tayyorlash (`NaN`, dublikatlar, tiplar, IQR, konsistentlik + `cafe_sales_hammasi.csv`) | [`amaliyot-05-tozalash.ipynb`](./01_2026-10-16_amaliyot_05_tozalash/amaliyot-05-tozalash.ipynb) | ✅ Bajarilgan |
| 2 | `2026-10-23` | **6-amaliyot:** Ma'lumotlarni birlashtirish va qayta shakllantirish (`concat`, `merge`, `join`, `pivot`, `melt`, `stack/unstack`) | [`amaliyot-06-birlashtirish.ipynb`](./02_2026-10-23_amaliyot_06_birlashtirish/amaliyot-06-birlashtirish.ipynb) | ✅ Bajarilgan |
| 3 | `2026-10-30` | **Oraliq nazorat:** NumPy va pandas (1–6 mavzular) + `tekshirish.py` | [`oraliq_nazorat_last.ipynb`](./03_2026-10-30_oraliq_nazorat/oraliq_nazorat_last.ipynb) | ✅ Bajarilgan |
| 4 | `2026-11-06` | **8-amaliyot:** `matplotlib` bilan grafik chizish va tahlil qilish (Line, Bar, Hist, Boxplot, Scatter, Subplots, Mini-loyiha) | [`amaliyot_08_matplotlib.ipynb`](./04_2026-11-06_amaliyot_08_matplotlib/amaliyot_08_matplotlib.ipynb) | ✅ Bajarilgan |
| 5 | `2026-11-13` | **10-amaliyot:** `seaborn` bilan odatlar va imtihon natijasi (`student_habits_performance.csv`) | [`amaliyot-10-seaborn-odatlar.ipynb`](./05_2026-11-13_amaliyot_10_seaborn/amaliyot-10-seaborn-odatlar.ipynb) | ✅ Bajarilgan |
| 6 | `2026-11-20` | **7-amaliyot:** Statistik detektiv — sonlar ortidagi haqiqat (`mean/median/mode`, `std/CV`, IQR/Tukey, `z-score`, Pearson/Spearman) | [`amaliyot-07-statistika.ipynb`](./06_2026-11-20_amaliyot_07_statistika/amaliyot-07-statistika.ipynb) | ✅ Bajarilgan |
| 7 | `2026-11-26` | **Yakuniy amaliy ish:** Talabalar hayoti — 36 ta mustaqil topshiriq (`Student_Depression_Dataset.csv` + eksport fayllar) | [`Data_Analysis_namunalar_va_topshiriqlar.ipynb`](./07_2026-11-26_talabalar_hayoti_tahlil/Data_Analysis_namunalar_va_topshiriqlar.ipynb) | ✅ Bajarilgan |
| 8 | `2026-12-04` | **10-amaliyot (Groupby):** «Superstore» — `groupby`, `agg`, `transform`, `filter`, `crosstab`, `pivot_table` (`90/90` avto-tekshiruv + direktorga hisobot) | [`amaliyot-10-superstore.ipynb`](./08_2026-12-04_groupby_amaliyot/amaliyot-10-superstore.ipynb) | ✅ Bajarilgan |
| 9 | `2026-12-11` | **11-amaliyot (Vaqt qatorlari):** Melburn kunlik minimal harorati (`resample`, `rolling`, `ewm`, `seasonal_decompose`, `plot_acf`, `shift`/`diff`) | [`amaliyot_11_timeseries.ipynb`](./10_2026-12-11_amaliyot_11_timeseries/amaliyot_11_timeseries.ipynb) | ✅ Bajarilgan |

## Ma'ruzalar (1–10 qismlar)

| # | Fayl | Mavzu | Colab Uy vazifasi |
|---:|---|---|---|
| 1 | [`maruza-01-kirish.pdf`](./maruzalar/maruza-01-kirish.pdf) | Ma'lumotlar tahlili — Kirish (DIKW, Git/GitHub, muhit) | [`01_kirish_uy_vazifasi.ipynb`](./00_1_2026-09-07_maruza_01_kirish/01_kirish_uy_vazifasi.ipynb) |
| 2 | [`maruza-02-numpy.pdf`](./maruzalar/maruza-02-numpy.pdf) | NumPy — vektorlashgan hisob | [`02_numpy_uy_vazifasi.ipynb`](./00_2_2026-09-14_maruza_02_numpy/02_numpy_uy_vazifasi.ipynb) |
| 3 | [`maruza-03-pandas.pdf`](./maruzalar/maruza-03-pandas.pdf) | Pandas asoslari | [`03_pandas_uy_vazifasi.ipynb`](./00_3_2026-09-18_maruza_03_pandas/03_pandas_uy_vazifasi.ipynb) |
| 4 | [`maruza-04-yuklash.pdf`](./maruzalar/maruza-04-yuklash.pdf) | Ma'lumotlarni yuklash | [`04_yuklash_formatlar_uy_vazifasi.ipynb`](./00_4_2026-09-27_maruza_04_yuklash/04_yuklash_formatlar_uy_vazifasi.ipynb) |
| 5 | [`maruza-05-tozalash.pdf`](./maruzalar/maruza-05-tozalash.pdf) | Ma'lumotlarni tozalash va tayyorlash | — |
| 6 | [`maruza-06-reshape.pdf`](./maruzalar/maruza-06-reshape.pdf) | Ma'lumotlarni birlashtirish va qayta shakllantirish | — |
| 7 | [`maruza-07-statistika.pdf`](./maruzalar/maruza-07-statistika.pdf) | Tavsifiy statistika | — |
| 8 | [`maruza-08-matplotlib.pdf`](./maruzalar/maruza-08-matplotlib.pdf) | Matplotlib bilan vizualizatsiya | — |
| 9 | [`maruza-09-seaborn.pdf`](./maruzalar/maruza-09-seaborn.pdf) | Seaborn bilan vizualizatsiya | — |
| 10 | [`maruza-10-groupby.pdf`](./maruzalar/maruza-10-groupby.pdf) | Guruhlash (`groupby`, `agg`, `transform`, `filter`) | — |

## Tayyor kodlar kutubxonasi (`da_utils` + Jupyter Snippets)

Istalgan Jupyter notebookda qayta ishlatiladigan tayyor funksiyalar to'plami va barcha mavzular bo'yicha snippetlar katalogi:

- **Python kutubxonasi:** [`da_utils/`](./da_utils/) (`cleaning.py`, `reshape.py`, `stats.py`, `viz.py`, `ml.py`)
- **Jupyter Snippets katalogi:** [`da_utils/jupyter_snippets_katalogi.ipynb`](./da_utils/jupyter_snippets_katalogi.ipynb)
- **Unit testlar:** [`tests/test_da_utils.py`](./tests/test_da_utils.py) (`pytest` bilan tekshirilgan)

```python
import da_utils as du

du.apply_default_style()
du.tozalik_hisoboti(df)
du.summary_stats(df)
du.plot_corr_heatmap(df)
results, models = du.evaluate_regression_baselines(df, target_col="exam_score")
```

## Ehtimoliy savollar bazasi (120 ta savol + alohida javoblar)

Imtihonga mustaqil tayyorlanish uchun barcha 8 bo'lim (NumPy, Pandas, Tozalash, Birlashtirish/Pivot/Melt, Statistika, Matplotlib, Seaborn, Machine Learning) bo'yicha yirik savollar bazasi:

- **Savollar (faqat savollar, 120 ta):** [`savollar_bazasi/savollar.md`](./savollar_bazasi/savollar.md) | [`savollar_bazasi.json`](./savollar_bazasi/savollar_bazasi.json)
- **Alohida javoblar kaliti (120 ta):** [`savollar_bazasi/javoblar.md`](./savollar_bazasi/javoblar.md) | [`javoblar_bazasi.json`](./savollar_bazasi/javoblar_bazasi.json)
- **Interaktiv sinov daftari (Jupyter):** [`savollar_bazasi/amaliy_sinov_mashq.ipynb`](./savollar_bazasi/amaliy_sinov_mashq.ipynb)

## Offline O'zbekcha Jupyter AI Makro (`jupyter_ai_macro`)

Lokal Ollama modeli yordamida Jupyter muhitida o'zbek tilidagi savollarga internetsiz javob generatsiya qilib, buferga yozuvchi va `A` signali beruvchi fon agenti:

- **Texnik topshiriq (v1.1):** [`jupyter_ai_macro/TZ.md`](./jupyter_ai_macro/TZ.md)
- **Foydalanish qo'llanmasi:** [`jupyter_ai_macro/README.md`](./jupyter_ai_macro/README.md)
- **Bitta buyruqli o'rnatuvchilar:** [`install.ps1`](./jupyter_ai_macro/install.ps1) (Windows) | [`install.sh`](./jupyter_ai_macro/install.sh) (Linux/macOS)
- **Avtomatlashtirilgan testlar:** [`tests/test_jupyter_ai_macro.py`](./tests/test_jupyter_ai_macro.py)

## Sertifikatlar

Data Analysis yo'nalishi bo'yicha olingan sertifikatlar ([`sertifikatlar/`](./sertifikatlar/)):

| # | Yo'nalish | Fayl |
|---:|---|---|
| 1 | Python | [`python.png`](./sertifikatlar/python.png) |
| 2 | Pandas | [`pandas.png`](./sertifikatlar/pandas.png) |
| 3 | Data Cleaning | [`data-cleaning.png`](./sertifikatlar/data-cleaning.png) |
| 4 | Data Visualization | [`data-visualization.png`](./sertifikatlar/data-visualization.png) |
| 5 | Intro to SQL | [`intro-to-sql.png`](./sertifikatlar/intro-to-sql.png) |
| 6 | Advanced SQL | [`advanced-sql.png`](./sertifikatlar/advanced-sql.png) |

<details>
<summary>Sertifikatlarni ko'rish (6 ta)</summary>

| Python | Pandas |
|---|---|
| ![Python](./sertifikatlar/python.png) | ![Pandas](./sertifikatlar/pandas.png) |

| Data Cleaning | Data Visualization |
|---|---|
| ![Data Cleaning](./sertifikatlar/data-cleaning.png) | ![Data Visualization](./sertifikatlar/data-visualization.png) |

| Intro to SQL | Advanced SQL |
|---|---|
| ![Intro to SQL](./sertifikatlar/intro-to-sql.png) | ![Advanced SQL](./sertifikatlar/advanced-sql.png) |

</details>

## Eslatma
- Har bir papkada notebook ishlashi uchun kerakli `.csv` va `.py` fayllar birga joylashtirilgan.
- Barcha notebooklar `jupyter nbconvert --execute` orqali to'liq ishga tushirilgan va barcha tekshiruv (`assert`) katakchalari muvaffaqiyatli o'tgan.
