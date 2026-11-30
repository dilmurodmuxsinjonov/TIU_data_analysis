# Data Analysis & Machine Learning — Javoblar Kaliti (120 ta savol)

Ushbu fayl [`savollar.md`](./savollar.md) dagi barcha **120 ta savol** uchun alohida javoblar, tayyor Python kodlari va qisqa izohlarni o'z ichiga oladi.

---

## 1-bo'lim. NumPy asoslari

### Javob 1.1 · 🟢 oson
a.mean(), a.min(), a.max() metodlaridan foydalaniladi.

```python
ortacha = harorat.mean()
eng_past = harorat.min()
eng_baland = harorat.max()
```

### Javob 1.2 · 🟢 oson
Vektorlashgan ko'paytirish: 15% chegirma = 0.85 ga ko'paytirish.

```python
chegirmali = narxlar * 0.85
```

### Javob 1.3 · 🟢 oson
Boolean mask `a > 15` massiv ichiga beriladi.

```python
katta = a[a > 15]  # array([22, 30])
```

### Javob 1.4 · 🟢 oson
1) `ndarray` bir xil tipdagi elementlarni uzluksiz xotirada saqlaydi (tez va kam xotira); 2) vektorlashgan amallarni (`a * 2`) siklsiz bajaradi; 3) ko'p o'lchamli matritsa operatsiyalari va broadcastingni qo'llab-quvvatlaydi.

### Javob 1.5 · 🟢 oson
`np.linspace(0, 100, 11)` boshlang'ich va oxirgi nuqtani o'z ichiga oladi.

```python
x = np.linspace(0, 100, 11)
```

### Javob 1.6 · 🟠 o'rta
Qatorlar bo'yicha yig'ish `axis=1` (5 ta son), ustunlar bo'yicha o'rtacha `axis=0` (4 ta son).

```python
filial_jami = savdo.sum(axis=1)
oy_ortacha = savdo.mean(axis=0)
```

### Javob 1.7 · 🟠 o'rta
`np.where(shart, rost_qiymat, yolgon_qiymat)` ishlatiladi.

```python
holat = np.where(ballar >= 60, 'Otdi', 'Yiqildi')
```

### Javob 1.8 · 🟠 o'rta
`[10, 999, 30, 40]`. NumPy slice (`a[1:3]`) nusxa emas, **view** qaytaradi — `b` o'zgarsa `a` ham o'zgaradi. Mustaqil nusxa uchun `.copy()` kerak.

```python
b = a[1:3].copy()
```

### Javob 1.9 · 🟠 o'rta
`np.clip(x, 0, 100)` qiymatlarni ko'rsatilgan chegaralarga siqadi.

```python
cheklangan = np.clip(x, 0, 100)  # array([0, 12, 100, 45, 100, 0])
```

### Javob 1.10 · 🟠 o'rta
`np.argmax(a)` maksimal qiymat indeksini (`3`) qaytaradi.

```python
idx = int(np.argmax(a))  # 3
```

### Javob 1.11 · 🟠 o'rta
`.reshape(3, 4)` va ustun kesish `[:, -1]` ishlatiladi.

```python
m = np.arange(1, 13).reshape(3, 4)
oxirgi_ustun = m[:, -1]  # array([4, 8, 12])
```

### Javob 1.12 · 🟠 o'rta
Broadcasting — turli shakldagi massivlarni nusxalamasdan elementma-element moslashtirish qoidasi (o'ngdan chapga o'lchamlar teng yoki 1 bo'lishi kerak). `(3, 4) + (4,)` ishlaydi; `(3, 4) + (3,)` xato (`ValueError`) beradi — uning uchun `(3, 1)` ga reshape qilish kerak.

```python
m + v_3[:, np.newaxis]
```

### Javob 1.13 · 🔴 murakkab
`keepdims=True` bilan `axis=1` yig'indisini `(2, 1)` shaklda saqlash shart, aks holda broadcasting xatosi chiqadi.

```python
ulush = m / m.sum(axis=1, keepdims=True)
```

### Javob 1.14 · 🔴 murakkab
`np.mean(x)` natijasi `nan` bo'ladi. `np.nanmean(x)` esa `20.0` qaytaradi.

```python
ortacha = np.nanmean(x)  # 20.0
```

### Javob 1.15 · 🔴 murakkab
NumPy'da `and` o'rniga `&` ishlatiladi va har bir shart qavsga olinadi.

```python
soni = int(((a > 10) & (a < 30) & (a % 2 == 0)).sum())  # 2 (12 va 18)
```

---

## 2-bo'lim. Pandas DataFrame asoslari, loc/iloc va groupby

### Javob 2.1 · 🟢 oson
`shape`, `columns`, `dtypes`/`info()` va `head()` asosiy tanishuv metodlari.

```python
print(df.shape)
print(df.columns.tolist())
df.info()
df.head()
```

### Javob 2.2 · 🟢 oson
1) `loc` **indeks yorlig'i** (label) bilan ishlaydi va oxirgi chegara (`3`) **kiradi** (4 ta qator). 2) `iloc` **pozitsiya** (0 dan boshlanuvchi butun son) bilan ishlaydi va oxirgi chegara (`3`) **kirmaydi** (3 ta qator).

### Javob 2.3 · 🟢 oson
`loc` orqali bir vaqtda qator filtri va ustun tanlash eng toza usul.

```python
natija = talabalar.loc[(talabalar['guruh'] == 'A') & (talabalar['ball'] >= 80), ['ism', 'ball']]
```

### Javob 2.4 · 🟢 oson
`idxmax()` maksimal qiymat indeksini beradi, `loc` bilan ism olinadi.

```python
yetakchi = talabalar.loc[talabalar['ball'].idxmax(), 'ism']
```

### Javob 2.5 · 🟢 oson
`value_counts()` sonini, `value_counts(normalize=True) * 100` foizini qaytaradi.

```python
soni = df['shahar'].value_counts()
foiz = (df['shahar'].value_counts(normalize=True) * 100).round(1)
```

### Javob 2.6 · 🟠 o'rta
`.isin([...])` ro'yxat bo'yicha tekshiradi; inkor qilish uchun `~df['shahar'].isin([...])`.

```python
tanlangan = df[df['shahar'].isin(['Toshkent', 'Samarqand', 'Buxoro'])]
```

### Javob 2.7 · 🟠 o'rta
`sort_values(by=[...], ascending=[True, False])` ishlatiladi.

```python
saralangan = talabalar.sort_values(by=['guruh', 'ball'], ascending=[True, False])
```

### Javob 2.8 · 🟠 o'rta
`drop(columns=...)` va `rename(columns=...)` zanjir bilan chaqiriladi.

```python
df2 = df.drop(columns=['vaqtincha']).rename(columns={'ball': 'imtihon_bali'})
```

### Javob 2.9 · 🟠 o'rta
`pd.cut(..., bins=[-np.inf, 3.0, 3.5, np.inf], right=False)` — `right=False` chap chegarani kiritib, o'ng chegarani chiqaradi (`[3.0, 3.5)`).

```python
df['CGPA_group'] = pd.cut(df['CGPA'], bins=[-np.inf, 3.0, 3.5, np.inf], right=False, labels=['<3.0', '3.0-3.49', '>=3.5'])
```

### Javob 2.10 · 🟠 o'rta
`.map({'Yes': 1, 'No': 0})` binar ustun yaratadi; uning `.mean() * 100` qiymati `Yes` foiziga teng.

```python
df['Depression_flag'] = df['Depression'].map({'Yes': 1, 'No': 0})
yes_foiz = round(df['Depression_flag'].mean() * 100, 2)
```

### Javob 2.11 · 🟠 o'rta
Nomlangan agregatsiya (`named aggregation`) eng o'qilishi oson usul.

```python
stat = df.groupby('shahar').agg(
    soni=('ball', 'count'),
    ortacha=('ball', 'mean'),
    mediana=('ball', 'median'),
    maks=('ball', 'max'),
)
```

### Javob 2.12 · 🔴 murakkab
`agg` har bir guruhni bitta qatorga qisqartiradi (uzunligi = guruhlar soni). `transform` esa asl DataFrame bilan **bir xil uzunlikda** Series qaytaradi — masalan, har talabaning ballidan o'z guruhi o'rtachasini ayirish yoki guruh o'rtachasi bilan `fillna` qilishda ishlatiladi.

```python
df['guruh_ortachasi'] = df.groupby('guruh')['ball'].transform('mean')
df['farq'] = df['ball'] - df['guruh_ortachasi']
```

### Javob 2.13 · 🔴 murakkab
Zanjirli indekslash (`df[...][...]`) vaqtinchalik nusxaga yozib qo'yishi mumkin. Har doim bitta `.loc[qator_sharti, ustun]` ishlatilishi kerak.

```python
df.loc[df['ball'] > 80, 'holat'] = 'Alo'
```

### Javob 2.14 · 🔴 murakkab
Avval `ball` bo'yicha kamayish tartibida saralab, keyin `groupby('guruh').head(2)` olinadi.

```python
top2 = df.sort_values('ball', ascending=False).groupby('guruh').head(2)
```

### Javob 2.15 · 🔴 murakkab
`select_dtypes(include='number')` sonli ustunlarni oladi.

```python
num = df.select_dtypes(include='number')
ulush = (num > num.mean()).mean().round(3)
```

---

## 3-bo'lim. Ma'lumotlarni tozalash (Data Cleaning)

### Javob 3.1 · 🟢 oson
IEEE 754 standartiga ko'ra `NaN == NaN` har doim `False`. Bo'sh qiymatlar faqat `.isna()` / `.notna()` bilan tekshiriladi.

```python
df[df['narx'].isna()]
```

### Javob 3.2 · 🟢 oson
`isna().sum()` va `isna().mean() * 100` ni `> 0` bilan filtrlaymiz.

```python
bosh = df.isna().sum()
foiz = (df.isna().mean() * 100).round(2)
pd.DataFrame({'soni': bosh, 'foiz': foiz})[bosh > 0]
```

### Javob 3.3 · 🟢 oson
MCAR — to'liq tasodifiy (`dropna` xavfsiz); MAR — boshqa kuzatilgan ustunga bog'liq; MNAR — qiymatning o'ziga bog'liq (masalan, kam maosh oluvchilar maoshini yozmaydi — `dropna` o'rtachani sun'iy oshirib siljitadi).

### Javob 3.4 · 🟢 oson
`pd.read_csv(..., na_values=[...])` ishlatiladi.

```python
df = pd.read_csv('fayl.csv', na_values=[0, 99, -999, 'N/A'])
```

### Javob 3.5 · 🟢 oson
Standart matn tozalash zanjiri: `.str.strip().str.lower().str.title()`.

```python
df['shahar'] = df['shahar'].str.strip().str.lower().str.title()
```

### Javob 3.6 · 🟠 o'rta
Avval `.str.replace(...)` bilan bo'shliq, vergul va `'som'` olinadi, so'ng `pd.to_numeric(..., errors='coerce')`.

```python
toza = narxlar.str.replace(' ', '', regex=False).str.replace(',', '', regex=False).str.replace('som', '', regex=False).str.strip()
raqam = pd.to_numeric(toza, errors='coerce')
```

### Javob 3.7 · 🟠 o'rta
Signal ustuni saqlanadi, so'ng `groupby().transform('median')` bilan to'ldiriladi.

```python
df['narx_bosh_edi'] = df['narx'].isna()
df['narx'] = df['narx'].fillna(df.groupby('kategoriya')['narx'].transform('median'))
```

### Javob 3.8 · 🟠 o'rta
1) `'Toshkent'` va `' toshkent '` Pandas uchun boshqa qiymat — matn tozalanmasa yashirin dublikat topilmaydi. 2) Parametrsiz `duplicated()` barcha ustun tengligini talab qiladi; masalan `vaqt` ustuni 1 sekund farq qilsa dublikat sezilmay qoladi, shuning uchun `subset=['email']` yoki `subset=['id']` beriladi.

### Javob 3.9 · 🟠 o'rta
Avval `yangilangan_vaqt` bo'yicha kamayish tartibida saralab, keyin `drop_duplicates(subset=['mijoz_id'], keep='first')`.

```python
df = df.sort_values('yangilangan_vaqt', ascending=False).drop_duplicates(subset=['mijoz_id'], keep='first')
```

### Javob 3.10 · 🟠 o'rta
`str.replace(r'\D', '', regex=True)` faqat raqamlarni qoldiradi; `str.match(...)` to'liq formatni tekshiradi.

```python
raqamlar = df['telefon'].str.replace(r'\D', '', regex=True)
togri = df['telefon'].str.match(r'^\+998\d{9}$')
```

### Javob 3.11 · 🟠 o'rta
`df['x'].replace(a, b)` butun katak qiymati aynan `a` ga teng bo'lsa almashtiradi; `df['x'].str.replace(a, b)` esa matn **ichidagi** `a` qism-satrini (substring) almashtiradi.

### Javob 3.12 · 🟠 o'rta
Outlierlarni kontekstni tekshirmasdan o'chirish xavfli — avval flag ustuni qo'yiladi.

```python
q1, q3 = df['maosh'].quantile([0.25, 0.75])
iqr = q3 - q1
df['maosh_outlier'] = (df['maosh'] < q1 - 1.5*iqr) | (df['maosh'] > q3 + 1.5*iqr)
```

### Javob 3.13 · 🔴 murakkab
Sanalarni `pd.to_datetime` ga o'girib, `.dt.days / 365.25` bilan yosh hisoblanadi.

```python
tug = pd.to_datetime(xodimlar['tugilgan_sana'])
ish = pd.to_datetime(xodimlar['ishga_kirgan'])
yosh = (ish - tug).dt.days / 365.25
xatolar = xodimlar[(tug > ish) | (yosh < 18)]
```

### Javob 3.14 · 🔴 murakkab
Domenga xos qoida bilan tiklash median/mean bilan to'ldirishdan ancha aniq.

```python
mask = cafe['Jami_summa'].isna() & cafe['Miqdor'].notna() & cafe['Birlik_narxi'].notna()
cafe.loc[mask, 'Jami_summa'] = cafe.loc[mask, 'Miqdor'] * cafe.loc[mask, 'Birlik_narxi']
```

### Javob 3.15 · 🔴 murakkab
Matn (`object`) ustunida `quantile()` ishlamaydi (avval tip to'g'irlanadi); matn tozalanmasa `'Toshkent'`/`' toshkent '` boshqa qiymat deb ko'rilib dublikat va `groupby` buziladi; outlier ham tiplar to'g'irlangach tekshiriladi.

---

## 4-bo'lim. Birlashtirish va qayta shakllantirish (concat, merge, pivot, melt)

### Javob 4.1 · 🟢 oson
`ignore_index=True` takroriy indekslarni oldini oladi.

```python
yanvar['oy'] = 'Yanvar'
fevral['oy'] = 'Fevral'
ikki_oy = pd.concat([yanvar, fevral], ignore_index=True)
```

### Javob 4.2 · 🟢 oson
Ustun bo'yicha birlashtirish `axis=1` bilan bajariladi.

```python
info = pd.concat([narxlar, qoldiq], axis=1)
```

### Javob 4.3 · 🟢 oson
`inner` (standart) — faqat ikkala jadvalda bor kalitlar; `left` — chap jadvalning barcha qatorlari; `right` — o'ng jadvalning barcha qatorlari; `outer` — ikkala jadvalning barcha qatorlari (mosi yo'q joyda `NaN`).

### Javob 4.4 · 🟢 oson
`inner`: 3 ta (1, 2, 3); `left`: 4 ta (1, 2, 3, 4); `right`: 4 ta (1, 2, 3, 5); `outer`: 5 ta (1, 2, 3, 4, 5).

### Javob 4.5 · 🟢 oson
`left_on='id', right_on='talaba_id', how='left'` ishlatiladi.

```python
birga = pd.merge(talabalar, davomat, left_on='id', right_on='talaba_id', how='left')
```

### Javob 4.6 · 🟠 o'rta
`indicator=True` qo'shilsa `_merge` ustuni (`left_only`, `right_only`, `both`) hosil bo'ladi.

```python
pd.merge(a, b, on='id', how='outer', indicator=True)
```

### Javob 4.7 · 🟠 o'rta
`df.join()` indeks bo'yicha standart holatda **left join** bajaradi.

```python
toliq = talabalar_i.join(telefon)
```

### Javob 4.8 · 🟠 o'rta
Agar `(index, columns)` juftligi jadvalda **bir martadan ko'p** uchrasa, `pivot()` xato (`Index contains duplicate entries`) beradi. `pivot_table()` esa takroriy qiymatlarni `aggfunc` (`mean`, `sum`, `count` va h.k.) bilan jamlaydi.

### Javob 4.9 · 🟠 o'rta
`aggfunc='sum', margins=True` ishlatiladi.

```python
hisobot = cheklar.pivot_table(index='kassir', columns='kun', values='summa', aggfunc='sum', margins=True, fill_value=0)
```

### Javob 4.10 · 🟠 o'rta
`melt(id_vars='shahar', var_name='kun', value_name='harorat')` va `groupby`.

```python
uzun = harorat.melt(id_vars='shahar', var_name='kun', value_name='harorat')
eng_issiq = uzun.groupby('shahar')['harorat'].max()
```

### Javob 4.11 · 🟠 o'rta
`pd.crosstab(..., normalize='index') * 100` har qator yig'indisini 100% qiladi.

```python
foiz = (pd.crosstab(df['Age_group'], df['Depression'], normalize='index') * 100).round(2)
```

### Javob 4.12 · 🟠 o'rta
MultiIndex murojaati `s.loc[('Yunusobod', 'Fevral')]`, 0-darajani ustunga chiqarish `s.unstack(level=0)`.

```python
val = s.loc[('Yunusobod', 'Fevral')]
filiallar_ustunda = s.unstack(level=0)
```

### Javob 4.13 · 🔴 murakkab
**6 ta** ($2 \times 3$, Dekart ko'paytmasi — many-to-many). Shuning uchun merge oldidan kalit noyobligini tekshirish yoki `validate='many_to_one'` berish tavsiya etiladi.

```python
pd.merge(chap, ong, on='id', how='left', validate='many_to_one')
```

### Javob 4.14 · 🔴 murakkab
4 bosqichli klassik ETL zanjiri: `concat` → `merge` → yangi ustun → `pivot_table`.

```python
chilonzor['filial'] = 'Chilonzor'
yunusobod['filial'] = 'Yunusobod'
savdo = pd.concat([chilonzor, yunusobod], ignore_index=True)
toliq = pd.merge(savdo, mahsulotlar, on='mahsulot', how='left')
toliq['tushum'] = toliq['soni'] * toliq['narx']
hisobot = toliq.pivot_table(index='mahsulot', columns='filial', values='tushum', aggfunc='sum')
```

### Javob 4.15 · 🔴 murakkab
`value_vars=` ro'yxatini berish yetarli (`id_vars` berilmasa faqat 2 ustun qoladi).

```python
vaqt_uzun = talaba.melt(value_vars=['oqish_soati', 'ijtimoiy_tarmoq', 'netflix'], var_name='faoliyat', value_name='soat')
```

---

## 5-bo'lim. Tavsifiy statistika va korrelyatsiya

### Javob 5.1 · 🟢 oson
O'rtacha (~10.9 mln) bitta direktor maoshi (58 mln) tufayli kuchli siljigan; mediana (4.25 mln) esa chetdagi qiymatga chidamli va odatiy xodim daromadini aniqroq ko'rsatadi.

### Javob 5.2 · 🟢 oson
`mode()` har doim Series qaytaradi, shuning uchun `.mode()[0]` olinadi.

```python
mean_v = s.mean()
med_v = s.median()
moda_v = int(s.mode()[0])
```

### Javob 5.3 · 🟢 oson
Pandas standart holatda tanlanma (sample) standart og'ishni (`ddof=1`, $n-1$ ga bo'ladi), NumPy esa bosh to'plamni (`ddof=0`, $n$ ga bo'ladi) hisoblaydi. `np.std(x, ddof=1)` pandas bilan bir xil natija beradi.

```python
np.std(s.values, ddof=1) == s.std()
```

### Javob 5.4 · 🟢 oson
Birliklari har xil bo'lgan ustunlarni std bilan emas, $CV = \text{std} / \text{mean}$ bilan solishtiriladi.

```python
cv = taksi[['masofa', 'narx']].std() / taksi[['masofa', 'narx']].mean()
eng_tarqoq = cv.idxmax()
```

### Javob 5.5 · 🟢 oson
`quantile(0.9)` 90-percentil; `(ball < 75).mean() * 100` percentil rangi.

```python
top10_chegara = talabalar['ball'].quantile(0.9)
percentil_rang = round((talabalar['ball'] < 75).mean() * 100, 1)
```

### Javob 5.6 · 🟠 o'rta
`std(B) == std(C)` (hamma songa 100 qo'shish tarqoqlikni o'zgartirmaydi), `std(D) == 2 * std(B)` (2 ga ko'paytirish std ni 2 marta oshiradi).

### Javob 5.7 · 🟠 o'rta
$z = (x - \mu) / \sigma$. Ali: $(82-70)/8 = 1.5$; Vali: $(88-80)/4 = 2.0$. Vali kuchliroq.

```python
z_ali = (82 - 70) / 8   # 1.5
z_vali = (88 - 80) / 4  # 2.0
```

### Javob 5.8 · 🟠 o'rta
Kuzatuvlarning ~68% i $\mu \pm 1\sigma$, ~95% i $\mu \pm 2\sigma$, ~99.7% i $\mu \pm 3\sigma$ oralig'ida yotadi.

```python
mu, s = b.mean(), b.std()
p1 = b.between(mu - s, mu + s).mean() * 100
p2 = b.between(mu - 2*s, mu + 2*s).mean() * 100
```

### Javob 5.9 · 🟠 o'rta
O'ngga og'gan (uzun o'ng dum) taqsimotda odatda `mean > median`; chapga og'gan (uzun chap dum) taqsimotda esa `mean < median` bo'ladi.

### Javob 5.10 · 🟠 o'rta
Manfiy korrelyatsiya ham kuchli bo'lishi mumkin, shuning uchun `.abs()` olinadi.

```python
eng_kuchli = talabalar.corr(numeric_only=True)['ball'].drop('ball').abs().idxmax()
```

### Javob 5.11 · 🟠 o'rta
Pearson faqat **chiziqli** bog'liqlikni o'lchaydi va outlierlarga juda sezgir. Spearman qiymatlarning **ranglari (tartibi)** asosida monoton bog'liqlikni o'lchaydi — outlierlarga chidamli va nochiziqli monoton bog'liqlikni ham ushlaydi.

```python
df['x'].corr(df['y'], method='spearman')
```

### Javob 5.12 · 🔴 murakkab
Pearson $r = 0.0$, chunki parabola simmetrik (bir tomonda kamayadi, ikkinchi tomonda oshadi) va chiziqli emas. Yo'q — $y$ to'liq $x$ ga bog'liq; shuning uchun sonni hisoblashdan oldin grafik (scatter) ko'rish shart.

### Javob 5.13 · 🔴 murakkab
**Soxta korrelyatsiya (confounding / uchinchi omil ta'siri)**. Harorat ikkalasini ham birga oshiradi; haroratni qat'iylashtirganda bog'liqlik yo'qoladi. Korrelyatsiya hech qachon sabab-oqibatni isbotlamaydi.

### Javob 5.14 · 🔴 murakkab
Tukey qoidasi simmetrik taqsimotga mo'ljallangan; o'ngga og'gan taqsimotda odatiy uzun dum ham outlier deb belgilanadi. Ularni o'chirish noto'g'ri — real pik/tirbandlik ma'lumotlari yo'qoladi.

### Javob 5.15 · 🔴 murakkab
1) 30 ta `NaN` bor (`260 - 230`); 2) `min = -2.0` (manfiy vaqt — mantiqiy xato); 3) `mean (7.9) >> median (2.4)` va `max = 168.0` (ekstremal outlierlar/o'ngga og'ish).

---

## 6-bo'lim. Matplotlib bilan vizualizatsiya

### Javob 6.1 · 🟢 oson
1) Line plot (`ax.plot`); 2) Bar / Horizontal bar (`ax.bar`, `ax.barh`); 3) Histogram (`ax.hist`); 4) Scatter plot (`ax.scatter`).

### Javob 6.2 · 🟢 oson
Legenda ko'rinishi uchun har bir `plot`da `label=` berilishi va oxirida `ax.legend()` chaqirilishi kerak.

```python
fig, ax = plt.subplots()
ax.plot(oylar, s2025, marker='o', label='2025')
ax.plot(oylar, s2024, linestyle='--', marker='s', label='2024')
ax.set_title('2024 vs 2025 oylik sotuv')
ax.set_xlabel('Oy'); ax.set_ylabel("Sotuv, mln so'm")
ax.legend(); plt.show()
```

### Javob 6.3 · 🟢 oson
`ax.axhline(np.mean(y), ls='--')` va `ax.annotate(..., xy=..., xytext=..., arrowprops=...)`.

```python
ax.axhline(np.mean(s2025), linestyle='--', color='gray')
i_max = int(np.argmax(s2025))
ax.annotate('Maksimum', xy=(i_max, s2025[i_max]), xytext=(i_max-2, s2025[i_max]-5), arrowprops=dict(arrowstyle='->'))
```

### Javob 6.4 · 🟢 oson
`barh` da eng kattasi tepada turishi uchun `sort_values(ascending=True)` qilinadi.

```python
s = df['shahar'].value_counts().sort_values()
fig, ax = plt.subplots()
bars = ax.barh(s.index, s.values)
ax.bar_label(bars, padding=3)
plt.show()
```

### Javob 6.5 · 🟢 oson
Bar chartda ko'z ustunlar **uzunligi nisbatini** solishtiradi; `0` dan boshlanmasa kichik farqlar 3–5 barobar kattaroq bo'lib ko'rinadi va o'quvchini chalg'itadi.

```python
ax.set_ylim(0, f.max() * 1.15)
```

### Javob 6.6 · 🟠 o'rta
`groupby('shahar')['ball'].agg(['mean', 'std'])` va `ax.bar(..., yerr=st['std'], capsize=6)`.

```python
st = df.groupby('shahar')['ball'].agg(['mean', 'std'])
fig, ax = plt.subplots()
ax.bar(st.index, st['mean'], yerr=st['std'], capsize=6)
plt.show()
```

### Javob 6.7 · 🟠 o'rta
`plt.show()` joriy figurani ko'rsatib tozalaydi (flush). Shuning uchun `fig.savefig('rasm.png', dpi=200, bbox_inches='tight')` **`plt.show()` dan oldin** yoki to'g'ridan-to'g'ri `fig` obyekti orqali chaqirilishi kerak.

```python
fig.savefig('rasm.png', dpi=200, bbox_inches='tight')
plt.show()
```

### Javob 6.8 · 🟠 o'rta
`sc = ax.scatter(..., c=..., cmap='viridis')` va `fig.colorbar(sc, label=...)`.

```python
fig, ax = plt.subplots()
sc = ax.scatter(df['boy'], df['ball'], c=df['telefon_min'], cmap='viridis', s=60)
fig.colorbar(sc, label='Telefon, daqiqa')
plt.show()
```

### Javob 6.9 · 🟠 o'rta
`axes[0, 0]`, `axes[0, 1]`, `axes[1, 0]`, `axes[1, 1]` va oxirida `fig.tight_layout()`.

```python
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
axes[0, 0].set_title('1'); axes[0, 1].set_title('2')
axes[1, 0].set_title('3'); axes[1, 1].set_title('4')
fig.tight_layout(); plt.show()
```

### Javob 6.10 · 🟠 o'rta
Matplotlib `boxplot` `NaN` qiymat bo'lsa bo'sh chiqadi — avval `.dropna()` qilish shart.

```python
ax.boxplot(df['uyqu'].dropna())
```

### Javob 6.11 · 🟠 o'rta
Avval `sort_values(ascending=False)`, keyin 2 rangli ro'yxat beriladi.

```python
f = fakultet.sort_values(ascending=False)
ranglar = ['orangered'] + ['lightsteelblue'] * (len(f) - 1)
ax.bar(f.index, f.values, color=ranglar)
```

### Javob 6.12 · 🟠 o'rta
`ax.axvspan(boshlanish, tugash, color='orangered', alpha=0.25)` vertikal polosa chizadi.

```python
ax.axvspan(t_start, t_end, color='orangered', alpha=0.25, label='Anomaliya')
```

### Javob 6.13 · 🔴 murakkab
Shaffoflik (`alpha=0.15..0.3`) va nuqta o'lchamini kichraytirish (`s=10..20`).

```python
ax.scatter(df['Age'], df['CGPA'], alpha=0.2, s=15)
```

### Javob 6.14 · 🔴 murakkab
1) Ma'lumotni saralash; 2) Bar chartda $y$ ni 0 dan boshlash; 3) Bitta sokin rang + faqat muhim elementni ajratuvchi urg'u rangi; 4) Xulosa aytuvchi sarlavha + o'q nomlari va birliklar; 5) Keraksiz bezaklarni olib, ustunlarga aniq raqam (`bar_label`) yozish.

### Javob 6.15 · 🔴 murakkab
`autopct='%1.1f%%'` va `ylabel=''` beriladi.

```python
df['Depression'].value_counts().plot(kind='pie', autopct='%1.1f%%', ylabel='')
plt.title('Depression ulushi'); plt.show()
```

---

## 7-bo'lim. Seaborn bilan vizualizatsiya

### Javob 7.1 · 🟢 oson
Tidy formatda har qator bitta kuzatuv, har ustun bitta o'zgaruvchi bo'ladi — shunda `x=`, `y=`, `hue=` to'g'ridan-to'g'ri ishlaydi. Keng jadval `df.melt(...)` bilan uzun qilinadi.

### Javob 7.2 · 🟢 oson
`sns.scatterplot(data=..., x=..., y=..., hue='jins', ax=ax)`.

```python
fig, ax = plt.subplots()
sns.scatterplot(data=talaba, x='oqish_soati', y='ball', hue='jins', ax=ax)
plt.show()
```

### Javob 7.3 · 🟢 oson
`sns.histplot(..., bins=20, kde=True)`.

```python
fig, ax = plt.subplots()
sns.histplot(data=talaba, x='oqish_soati', bins=20, kde=True, ax=ax)
plt.show()
```

### Javob 7.4 · 🟢 oson
`cut=0` — zichlik egri chizig'i ma'lumotning real min/max chegarasidan (masalan, 0 soatdan pastga yoki 100 balldan yuqoriga) chiqib ketmasligini ta'minlaydi. `common_norm=False` — har xil hajmli guruhlarni o'z yuzasi bo'yicha alohida normallaydi.

### Javob 7.5 · 🟢 oson
`y=` berilsa gorizontal bo'ladi; `order=df[col].value_counts().index` saralaydi.

```python
fig, ax = plt.subplots()
order = talaba['ota_ona_talimi'].value_counts().index
sns.countplot(data=talaba, y='ota_ona_talimi', order=order, ax=ax)
for c in ax.containers: ax.bar_label(c)
plt.show()
```

### Javob 7.6 · 🟠 o'rta
Seaborn **`NaN` qiymatlarni jimgina tashlab yuboradi**! Grafikdan oldin bo'sh qiymatlarni tekshirish va kerak bo'lsa `fillna("Noma'lum")` qilish shart.

```python
talaba['ota_ona_talimi'] = talaba['ota_ona_talimi'].fillna("Noma'lum")
```

### Javob 7.7 · 🟠 o'rta
`boxplot` — median, IQR va outlierlarni ixcham solishtirish; `violinplot` — taqsimot shakli va ko'p cho'qqilikni ko'rish (kuzatuv ko'p bo'lsa); `swarmplot` — kam kuzatuvda (~50–150) har bir nuqtani ko'rsatish. 1000+ nuqtada `swarmplot` juda sekin ishlaydi va nuqtalar joylashmay qoladi (oldin `.sample()` olinadi).

### Javob 7.8 · 🟠 o'rta
Ikkalasiga bir xil `ax=ax` beriladi; violinda `inner=None, cut=0`.

```python
kichik = talaba.sample(90, random_state=7)
fig, ax = plt.subplots()
sns.violinplot(data=kichik, x='ruhiy_toifa', y='ball', inner=None, cut=0, color='lightsteelblue', ax=ax)
sns.swarmplot(data=kichik, x='ruhiy_toifa', y='ball', color='k', size=3, ax=ax)
plt.show()
```

### Javob 7.9 · 🟠 o'rta
`mask=np.triu(np.ones_like(C, dtype=bool))`, `cmap='RdBu_r'`, `center=0`, `vmin=-1`, `vmax=1`.

```python
C = talaba[sonli].corr()
mask = np.triu(np.ones_like(C, dtype=bool))
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(C, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0, vmin=-1, vmax=1, ax=ax)
plt.show()
```

### Javob 7.10 · 🟠 o'rta
Axes-level funksiyalar `ax=ax` qabul qiladi va mavjud subplotga chiziladi. Figure-level funksiyalar o'zining `FacetGrid`/`PairGrid` oynasini yaratadi, `ax=` **qabul qilmaydi**, lekin `col=` / `row=` bilan panellarga bo'la oladi.

### Javob 7.11 · 🟠 o'rta
`g = sns.lmplot(data=talaba, x='oqish_soati', y='ball', hue='ish', ...)`.

```python
g = sns.lmplot(data=talaba, x='oqish_soati', y='ball', hue='ish', scatter_kws={'alpha': 0.3, 's': 15}, height=4)
plt.show()
```

### Javob 7.12 · 🟠 o'rta
Tartiblangan kategoriyalar trendi uchun `pointplot` barplotdan aniqroq. Ishonch oraliqlari ustma-ust tushsa, guruhlar farqi statistik jihatdan ishonchsiz (tasodif bo'lishi mumkin).

```python
fig, ax = plt.subplots()
sns.pointplot(data=talaba, x='ruhiy_holat', y='ball', errorbar=('ci', 95), capsize=0.2, ax=ax)
plt.show()
```

### Javob 7.13 · 🔴 murakkab
`corner=True` va `kind='reg'` ishlatiladi.

```python
g = sns.pairplot(talaba, vars=['oqish_soati', 'netflix', 'ball'], corner=True, kind='reg', plot_kws={'scatter_kws': {'alpha': 0.3, 's': 10}})
plt.show()
```

### Javob 7.14 · 🔴 murakkab
`col='internet'` va `col_order=['Poor', 'Average', 'Good']` beriladi.

```python
g = sns.displot(data=talaba, x='oqish_soati', kind='hist', bins=15, kde=True, col='internet', col_order=['Poor', 'Average', 'Good'], height=3.3)
plt.show()
```

### Javob 7.15 · 🔴 murakkab
Barcha nuqtalar vertikal chiziqlarga ustma-ust tushib, zichlik ko'rinmay qoladi; `x_jitter` nuqtalarni vizual ravishda biroz siljitadi (regressiya chizig'iga ta'sir qilmasdan).

```python
sns.regplot(data=talaba, x='ruhiy_holat', y='ball', x_jitter=0.2)
```

---

## 8-bo'lim. Machine Learning asoslari (scikit-learn)

### Javob 8.1 · 🟢 oson
Supervised — maqsadli javob (`y`) mavjud: **regressiya** uzluksiz son bashorat qiladi (imtihon bali, uy narxi), **klassifikatsiya** toifa bashorat qiladi (spam/not spam, Depression Yes/No). Unsupervised — `y` yo'q, ma'lumotdan tuzilma/klasterlar topiladi (K-Means, PCA).

### Javob 8.2 · 🟢 oson
`train_test_split(..., test_size=0.2, random_state=42, stratify=y)`.

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
```

### Javob 8.3 · 🟢 oson
Overfitting: train natijasi juda yuqori (masalan 99%), test natijasi past (65%) — model shovqinni yodlab olgan. Underfitting: train ham, test ham past — model juda sodda.

### Javob 8.4 · 🟢 oson
Bu **data leakage** (ma'lumot sizib chiqishi): test to'plamining o'rtachasi/medianasi train bosqichiga aralashib, test bahosi sun'iy yuqori chiqadi. To'g'ri usul: `fit` faqat `X_train`da, `transform` esa `X_test`da (eng yaxshisi `Pipeline` ichida).

### Javob 8.5 · 🟢 oson
`mean_absolute_error`, `root_mean_squared_error`, `r2_score` ishlatiladi.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
model = LinearRegression().fit(X_train, y_train)
pred = model.predict(X_test)
print(mean_absolute_error(y_test, pred), root_mean_squared_error(y_test, pred), r2_score(y_test, pred))
```

### Javob 8.6 · 🟠 o'rta
Hamma uchun 'sog'lom' deydigan sodda model ham 95% Accuracy oladi, lekin birorta kasalni topolmaydi. Bunday hollarda **Precision**, **Recall**, **F1-score**, **ROC-AUC** va **Confusion Matrix** ga qarash shart.

### Javob 8.7 · 🟠 o'rta
$\text{Precision} = TP / (TP + FP)$ (ijobiy deganlarimizdan qanchasi haqiqatan ijobiy); $\text{Recall} = TP / (TP + FN)$ (haqiqiy ijobiylardan qanchasini topa oldik). Tibbiy skriningda kasalni o'tkazib yubormaslik ($FN$ ni kamaytirish) uchun **Recall** muhimroq.

### Javob 8.8 · 🟠 o'rta
`ColumnTransformer` va `Pipeline` data leakage'siz ishlaydi.

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
prep = ColumnTransformer([
    ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), num_cols),
    ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore'))]), cat_cols),
])
```

### Javob 8.9 · 🟠 o'rta
Agar test to'plamida yoki real ishlab chiqarishda train'da uchramagan yangi kategoriya kelib qolsa, dastur `ValueError` berib to'xtab qolmasligi uchun (barcha ohe ustunlari 0 bo'ladi).

### Javob 8.10 · 🟠 o'rta
CV bitta tasodifiy bo'linishga tayanmasdan barqarorroq baho beradi.

```python
from sklearn.model_selection import cross_val_score
scores = cross_val_score(pipe, X, y, cv=5, scoring='f1')
print(scores.mean().round(3), '+/-', scores.std().round(3))
```

### Javob 8.11 · 🟠 o'rta
Masofa va gradientga asoslangan modellar katta shkaladagi ustunga (masalan maosh millionlarda vs yosh 20–40) haddan tashqari og'irlik beradi. Daraxtlar esa faqat bo'lish chegarasi (`x > t`) bilan ishlagani uchun monoton masshtablashga befarq.

### Javob 8.12 · 🟠 o'rta
`sklearn.metrics` dan ikkala funksiya chaqiriladi.

```python
from sklearn.metrics import confusion_matrix, classification_report
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
```

### Javob 8.13 · 🔴 murakkab
Ridge ($L_2$) koeffitsiyentlarni kichraytiradi, lekin aniq 0 qilmaydi (multikollinearlikda barqaror). Lasso ($L_1$) ayrim koeffitsiyentlarni aynan **0** ga tushirib, avtomatik xususiyat tanlash (feature selection) bajaradi.

### Javob 8.14 · 🔴 murakkab
MAE barcha xatolarni chiziqli (teng) baholaydi; RMSE esa xatolarni kvadratga oshirgani uchun **katta xatolarni (outlierlarni)** ancha qattiqroq jazolaydi ($\text{RMSE} \ge \text{MAE}$).

### Javob 8.15 · 🔴 murakkab
`pipe.named_steps['prep'].get_feature_names_out()` va `model.feature_importances_` birlashtiriladi.

```python
names = pipe.named_steps['prep'].get_feature_names_out()
imp = pd.Series(pipe.named_steps['model'].feature_importances_, index=names).sort_values(ascending=False)
print(imp.head(5))
```
