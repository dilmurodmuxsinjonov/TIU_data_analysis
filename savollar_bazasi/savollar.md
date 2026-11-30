# Data Analysis & Machine Learning — Ehtimoliy Savollar Bazasi (120 ta savol)

Ushbu faylda faqat **savollar** jamlangan. Barcha javoblar, kod yechimlari va izohlar alohida [`javoblar.md`](./javoblar.md) faylida joylashgan.

## Bo'limlar bo'yicha tarkib

| # | Bo'lim | Savollar soni | ID oralig'i |
|---:|---|---:|---|
| 1 | NumPy asoslari | 15 | `1.1` – `1.15` |
| 2 | Pandas DataFrame asoslari, loc/iloc va groupby | 15 | `2.1` – `2.15` |
| 3 | Ma'lumotlarni tozalash (Data Cleaning) | 15 | `3.1` – `3.15` |
| 4 | Birlashtirish va qayta shakllantirish (concat, merge, pivot, melt) | 15 | `4.1` – `4.15` |
| 5 | Tavsifiy statistika va korrelyatsiya | 15 | `5.1` – `5.15` |
| 6 | Matplotlib bilan vizualizatsiya | 15 | `6.1` – `6.15` |
| 7 | Seaborn bilan vizualizatsiya | 15 | `7.1` – `7.15` |
| 8 | Machine Learning asoslari (scikit-learn) | 15 | `8.1` – `8.15` |

> **Maslahat:** Avval savolga mustaqil javob yozib ko'ring, keyin `javoblar.md` dan yoki `amaliy_sinov_mashq.ipynb` da `javobni_kor('ID')` funksiyasi bilan tekshiring.

---

## 1-bo'lim. NumPy asoslari

### Savol 1.1 · 🟢 oson · *Amaliy kod*
`harorat = np.array([12.5, 15.0, 9.8, 20.1, 17.3])` massivining o'rtacha qiymati, minimumi va maksimumini toping.

### Savol 1.2 · 🟢 oson · *Amaliy kod*
`narxlar = np.array([10000, 25000, 8000, 15000])` massividagi barcha narxlarga sikl ishlatmasdan 15% chegirma qo'llang.

### Savol 1.3 · 🟢 oson · *Amaliy kod*
`a = np.array([4, 15, 22, 9, 30, 11])` massividan 15 dan katta barcha elementlarni boolean mask bilan ajratib oling.

### Savol 1.4 · 🟢 oson · *Nazariy*
Python `list` va NumPy `ndarray` o'rtasidagi 3 ta asosiy farqni sanab o'ting.

### Savol 1.5 · 🟢 oson · *Amaliy kod*
0 dan 100 gacha (100 ham kirsin) teng oraliqli 11 ta son yaratuvchi NumPy buyrug'ini yozing.

### Savol 1.6 · 🟠 o'rta · *Amaliy kod*
`savdo` matritsasi shakli `(5, 4)` (5 filial × 4 oy). Har bir filialning 4 oylik jami savdosini va har bir oyning barcha filiallar bo'yicha o'rtachasini toping.

### Savol 1.7 · 🟠 o'rta · *Amaliy kod*
`ballar = np.array([45, 72, 88, 59, 95, 60])` massivida 60 va undan yuqori qiymatlarni `'Otdi'`, pastlarini `'Yiqildi'` deb belgilang (siklsiz).

### Savol 1.8 · 🟠 o'rta · *Kod tahlili / Tuzoq*
Quyidagi kod natijasi nima bo'ladi?
```python
a = np.array([10, 20, 30, 40])
b = a[1:3]
b[0] = 999
print(a)
```

### Savol 1.9 · 🟠 o'rta · *Amaliy kod*
`x = np.array([-5, 12, 108, 45, 130, 0])` massividagi barcha qiymatlarni `[0, 100]` oralig'iga cheklang (0 dan kichigi 0, 100 dan kattasi 100 bo'lsin).

### Savol 1.10 · 🟠 o'rta · *Amaliy kod*
`a = np.array([12, 45, 7, 89, 34])` massivida eng katta elementning qiymatini emas, uning **indeksini** toping.

### Savol 1.11 · 🟠 o'rta · *Amaliy kod*
Uzunligi 12 bo'lgan 1D massivni (`np.arange(1, 13)`) 3 qator va 4 ustunli 2D matritsaga aylantiring hamda oxirgi ustunni ajratib oling.

### Savol 1.12 · 🟠 o'rta · *Nazariy*
NumPy'da **broadcasting** nima? `(3, 4)` shakldagi matritsaga `(4,)` shakldagi vektorni qo'shsa bo'ladimi? `(3,)` shakldagi vektornichi?

### Savol 1.13 · 🔴 murakkab · *Amaliy kod*
`m = np.array([[10, 20, 30], [5, 15, 25]])` matritsasining har bir qatorini o'z qatori yig'indisiga bo'lib, ulushlarga (har qator yig'indisi 1.0 bo'ladigan) aylantiring.

### Savol 1.14 · 🔴 murakkab · *Amaliy kod*
`x = np.array([10.0, np.nan, 20.0, 30.0, np.nan])` massivida `np.mean(x)` nima qaytaradi va `NaN`larni inobatga olmay o'rtachani qanday hisoblash kerak?

### Savol 1.15 · 🔴 murakkab · *Amaliy kod*
Murakkab boolean shart: `a = np.array([5, 12, 18, 25, 31, 40])` massividan `10` va `30` orasidagi (chegaralar kirmaydi) **juft** sonlar nechta ekanini bir qatorda toping.

---

## 2-bo'lim. Pandas DataFrame asoslari, loc/iloc va groupby

### Savol 2.1 · 🟢 oson · *Amaliy kod*
`df` DataFrame'ning o'lchamini, ustun nomlarini, ustun turlarini va dastlabki 5 qatorini chiqaruvchi buyruqlarni yozing.

### Savol 2.2 · 🟢 oson · *Nazariy*
`df.loc[0:3]` va `df.iloc[0:3]` o'rtasidagi ikkita muhim farq nima?

### Savol 2.3 · 🟢 oson · *Amaliy kod*
`talabalar` jadvalidan `guruh == 'A'` va `ball >= 80` shartini qanoatlantiruvchi talabalarning faqat `ism` va `ball` ustunlarini ajratib oling.

### Savol 2.4 · 🟢 oson · *Amaliy kod*
`talabalar` jadvalida eng yuqori ball olgan talabaning **ismini** toping.

### Savol 2.5 · 🟢 oson · *Amaliy kod*
`df['shahar']` ustunidagi har bir shaharning nechta marta uchraganini va uning foiz ulushini toping.

### Savol 2.6 · 🟠 o'rta · *Amaliy kod*
`df` jadvalidan shahri `'Toshkent'`, `'Samarqand'` yoki `'Buxoro'` bo'lgan qatorlarni `|` takrorlamasdan ixcham filtrlang.

### Savol 2.7 · 🟠 o'rta · *Amaliy kod*
`talabalar` jadvalini avval `guruh` bo'yicha o'sish, har bir guruh ichida esa `ball` bo'yicha **kamayish** tartibida saralang.

### Savol 2.8 · 🟠 o'rta · *Amaliy kod*
`df` jadvalidan `vaqtincha` ustunini o'chiring va `ball` ustuni nomini `imtihon_bali` ga o'zgartiring (asl jadvalni buzmasdan yangi `df2` yarating).

### Savol 2.9 · 🟠 o'rta · *Amaliy kod*
`df['CGPA']` ustunidan 3 toifali `CGPA_group` ustuni yarating: `3.0 dan kichik`, `3.0 dan 3.5 gacha (3.5 kirmaydi)`, `3.5 va undan yuqori`.

### Savol 2.10 · 🟠 o'rta · *Amaliy kod*
`df['Depression']` (`'Yes'` / `'No'`) ustunidan `1` / `0` qiymatli `Depression_flag` ustunini yarating va `Yes` ulushini foizda hisoblang.

### Savol 2.11 · 🟠 o'rta · *Amaliy kod*
Har bir `shahar` bo'yicha talabalar soni, o'rtacha ball, median ball va maksimal ballni **bitta** `groupby().agg()` jadvalida hisoblang.

### Savol 2.12 · 🔴 murakkab · *Nazariy*
`groupby().agg('mean')` va `groupby().transform('mean')` o'rtasidagi asosiy farq nima va `transform` qachon kerak bo'ladi?

### Savol 2.13 · 🔴 murakkab · *Kod tahlili / Tuzoq*
Nima uchun `df[df['ball'] > 80]['holat'] = 'Alo'` yozish xato (`SettingWithCopyWarning` yoki o'zgarish saqlanmasligi) keltirib chiqarishi mumkin? To'g'ri yozilishi qanday?

### Savol 2.14 · 🔴 murakkab · *Amaliy kod*
Har bir `guruh` ichida eng yuqori ball olgan **top-2** talabani ajratib oluvchi Pandas kodini yozing.

### Savol 2.15 · 🔴 murakkab · *Amaliy kod*
`df` jadvalidan faqat sonli ustunlarni avtomatik tanlang va har bir ustunning o'rtacha qiymatidan katta qiymatlar ulushini hisoblang.

---

## 3-bo'lim. Ma'lumotlarni tozalash (Data Cleaning)

### Savol 3.1 · 🟢 oson · *Kod tahlili / Tuzoq*
Nima uchun `df[df['narx'] == np.nan]` yoki `df[df['narx'] == None]` bo'sh jadval qaytaradi? To'g'ri tekshirish usuli qanday?

### Savol 3.2 · 🟢 oson · *Amaliy kod*
Har bir ustundagi bo'sh qiymatlar sonini va foizini faqat bo'sh qiymati bor ustunlar uchun chiqaring.

### Savol 3.3 · 🟢 oson · *Nazariy*
Bo'sh qiymatlarning uch turi — **MCAR, MAR va MNAR** nimasi bilan farq qiladi? Qaysi birida `dropna()` natijani tizimli siljitib yuboradi?

### Savol 3.4 · 🟢 oson · *Amaliy kod*
CSV faylni o'qishdayoq `0`, `99`, `-999` va `'N/A'` qiymatlarini yashirin `NaN` sifatida yuklang.

### Savol 3.5 · 🟢 oson · *Amaliy kod*
`df['shahar']` ustunidagi `' Toshkent '`, `'TOSHKENT'`, `'toshkent'` kabi qiymatlarni bir xil `'Toshkent'` formatiga keltiring.

### Savol 3.6 · 🟠 o'rta · *Amaliy kod*
`narxlar = pd.Series(['4500', '12 000', '8,000', "noma'lum", '3000 som'])` ustunini `float` tipiga xatosiz o'giring (`noma'lum` → `NaN`).

### Savol 3.7 · 🟠 o'rta · *Amaliy kod*
`df['narx']` ustunidagi bo'sh qiymatlarni global o'rtacha bilan emas, har bir `kategoriya` ning o'z **medianasi** bilan to'ldiring va avval bo'sh bo'lganini ko'rsatuvchi `narx_bosh_edi` ustuni qo'shing.

### Savol 3.8 · 🟠 o'rta · *Nazariy*
Nima uchun dublikatlarni tekshirishdan **oldin** matn ustunlarini tozalash (`strip`, `lower`) va `subset=` parametrini ko'rsatish muhim?

### Savol 3.9 · 🟠 o'rta · *Amaliy kod*
Bir mijoz bir necha marta yangilangan jadvalda har bir `mijoz_id` uchun faqat **eng so'nggi** (`yangilangan_vaqt` eng katta) yozuvni qoldiring.

### Savol 3.10 · 🟠 o'rta · *Amaliy kod*
Regex yordamida `telefon` ustunidan barcha raqam bo'lmagan belgilarni olib tashlang va `^+998\d{9}$` formatiga mos kelishini tekshiring.

### Savol 3.11 · 🟠 o'rta · *Nazariy*
`df['x'].replace(a, b)` va `df['x'].str.replace(a, b)` o'rtasidagi farq nima?

### Savol 3.12 · 🟠 o'rta · *Amaliy kod*
`df['maosh']` ustunida IQR usuli bilan outlier chegaralarini hisoblang va outlierlarni **o'chirmasdan** `maosh_outlier` boolean ustunida belgilang.

### Savol 3.13 · 🔴 murakkab · *Amaliy kod*
Konsistentlik tekshiruvi: `xodimlar` jadvalida `tugilgan_sana` va `ishga_kirgan` ustunlaridan ishga kirish yoshini hisoblang hamda 18 yoshdan kichik yoki `tugilgan_sana > ishga_kirgan` qatorlarni toping.

### Savol 3.14 · 🔴 murakkab · *Amaliy kod*
`cafe` jadvalida `Jami_summa` bo'sh (`NaN`), lekin `Miqdor` va `Birlik_narxi` ma'lum bo'lgan qatorlarda `Jami_summa` ni formula orqali tiklang.

### Savol 3.15 · 🔴 murakkab · *Nazariy*
Ma'lumot tozalashning to'g'ri ketma-ketligi nima uchun muhim? (Masalan, tiplarni to'g'irlashdan oldin IQR hisoblash yoki matn tozalashdan oldin dublikat tekshirish nima oqibatga olib keladi?)

---

## 4-bo'lim. Birlashtirish va qayta shakllantirish (concat, merge, pivot, melt)

### Savol 4.1 · 🟢 oson · *Amaliy kod*
`yanvar` va `fevral` jadvallariga `oy` ustunini qo'shib, ularni ustma-ust (`concat`) birlashtiring va indeksni `0, 1, 2, ...` qilib qayta raqamlang.

### Savol 4.2 · 🟢 oson · *Amaliy kod*
Bir xil indeksli `narxlar` va `qoldiq` jadvallarini yonma-yon birlashtiring.

### Savol 4.3 · 🟢 oson · *Nazariy*
`pd.merge` dagi `inner`, `left`, `right`, `outer` birlashtirish turlari nimasi bilan farq qiladi? Standart (`default`) qiymat qaysi?

### Savol 4.4 · 🟢 oson · *Kod tahlili / Tuzoq*
`talabalar`da `id = [1, 2, 3, 4]`, `baholar`da `id = [1, 2, 3, 5]`. `inner`, `left`, `right` va `outer` merge natijasida nechta qator chiqadi?

### Savol 4.5 · 🟢 oson · *Amaliy kod*
Kalit ustun nomi `talabalar`da `'id'`, `davomat`da `'talaba_id'` bo'lsa, barcha talabalarni saqlab qolgan holda qanday birlashtirasiz?

### Savol 4.6 · 🟠 o'rta · *Amaliy kod*
`pd.merge` da qaysi qator faqat chap jadvaldan, qaysi biri faqat o'ngdan va qaysi biri ikkalasidan kelganini tekshirish uchun qaysi parametr ishlatiladi?

### Savol 4.7 · 🟠 o'rta · *Amaliy kod*
`talabalar_i` (`id` indeksda) jadvaliga indeksi `id` bo'lgan `telefon` jadvalini `join()` bilan qo'shing. `join()` standart holatda qaysi join turini bajaradi?

### Savol 4.8 · 🟠 o'rta · *Nazariy*
`pivot()` va `pivot_table()` o'rtasidagi asosiy farq nima? Qachon `pivot()` `ValueError` beradi?

### Savol 4.9 · 🟠 o'rta · *Amaliy kod*
`cheklar` (`kassir`, `kun`, `summa`) jadvalidan har bir kassir har kuni jami qancha savdo qilganini va qator/ustun jami (`All`) ni ko'rsatuvchi `pivot_table` tuzing.

### Savol 4.10 · 🟠 o'rta · *Amaliy kod*
Keng jadval `harorat` (`shahar`, `Du`, `Se`, `Ch`) ni uzun (tidy) shaklga (`shahar`, `kun`, `harorat`) o'tkazing va har shaharning maksimal haroratini toping.

### Savol 4.11 · 🟠 o'rta · *Amaliy kod*
`Age_group` va `Depression` kesishmasida har bir yosh guruhi ichidagi `Yes`/`No` ulushini foizda ko'rsatuvchi `crosstab` yozing.

### Savol 4.12 · 🟠 o'rta · *Amaliy kod*
`keng` jadvalidan `s = keng.stack()` orqali ikki darajali indeksli (`filial`, `oy`) Series hosil qilindi. `'Yunusobod'` filialining `'Fevral'` qiymatini qanday olasiz va `filial`ni ustunga chiqarish uchun qanday `unstack` qilasiz?

### Savol 4.13 · 🔴 murakkab · *Kod tahlili / Tuzoq*
Chap jadvalda `id=1` 2 marta, o'ng jadvalda `id=1` 3 marta uchrasa, `pd.merge(chap, ong, on='id', how='inner')` natijasida `id=1` uchun nechta qator hosil bo'ladi?

### Savol 4.14 · 🔴 murakkab · *Amaliy kod*
Do'konning 2 ta filiali (`chilonzor`, `yunusobod`) savdo jadvallarini `concat` qilib, `mahsulotlar` (`narx`) bilan `merge` qiling, `tushum = soni * narx` hisoblang va `mahsulot × filial` jami tushum jadvalini tuzing.

### Savol 4.15 · 🔴 murakkab · *Amaliy kod*
`talaba` jadvalidagi `oqish_soati`, `ijtimoiy_tarmoq`, `netflix` ustunlarini `id_vars` siz faqat 2 ta (`faoliyat`, `soat`) ustunli uzun jadvalga aylantiring.

---

## 5-bo'lim. Tavsifiy statistika va korrelyatsiya

### Savol 5.1 · 🟢 oson · *Nazariy*
Maoshlar `[3, 3, 3.5, 4, 4.5, 5, 6, 58]` (mln so'm). O'rtacha (mean) va mediana qanday farqlanadi? Qaysi biri 'odatiy xodim' maoshini to'g'riroq ifodalaydi?

### Savol 5.2 · 🟢 oson · *Amaliy kod*
`s = pd.Series([5, 4, 5, 3, 5, 2, 4])` seriyasining o'rtachasi, medianasi va modasini (bitta butun son sifatida) hisoblang.

### Savol 5.3 · 🟢 oson · *Nazariy*
Nima uchun `pandas`dagi `s.std()` va `numpy`dagi `np.std(s.values)` turlicha natija beradi? Ularni qanday tenglashtirish mumkin?

### Savol 5.4 · 🟢 oson · *Amaliy kod*
Masofa (km) va narx (so'm) ustunlaridan qaysi biri nisbatan ko'proq tarqoq ekanini **variatsiya koeffitsiyenti (CV)** orqali aniqlang.

### Savol 5.5 · 🟢 oson · *Amaliy kod*
Eng yaxshi 10% talabaga stipendiya berish uchun minimal chegara ballni (90-percentil) va 75 ball olgan talabaning percentil rangini (necha foiz talabadan qat'iy yuqori) toping.

### Savol 5.6 · 🟠 o'rta · *Kod tahlili / Tuzoq*
Hisoblamasdan ayting: `B = [4, 5, 5, 6]`, `C = [104, 105, 105, 106]`, `D = [8, 10, 10, 12]` to'plamlarining standart chetlanishlari qanday munosabatda?

### Savol 5.7 · 🟠 o'rta · *Amaliy kod*
Ali matematikadan 82 (sinf: $\mu=70, \sigma=8$), Vali fizikadan 88 (sinf: $\mu=80, \sigma=4$) oldi. Z-ball orqali qaysi biri o'z sinfiga nisbatan kuchliroq ekanini hisoblang.

### Savol 5.8 · 🟠 o'rta · *Nazariy*
Normal taqsimotda **68–95–99.7** qoidasi nimani anglatadi? Uni pandasda `[mu - s, mu + s]` uchun qanday tekshirasiz?

### Savol 5.9 · 🟠 o'rta · *Nazariy*
`skew() > 0` (o'ngga og'gan) va `skew() < 0` (chapga og'gan) taqsimotda `mean` va `median` o'zaro qanday joylashadi?

### Savol 5.10 · 🟠 o'rta · *Amaliy kod*
`talabalar` jadvalida `ball` ustuni bilan mutlaq qiymat bo'yicha eng kuchli korrelyatsiyaga ega ustunni (o'zidan tashqari) toping.

### Savol 5.11 · 🟠 o'rta · *Nazariy*
Pearson va Spearman korrelyatsiyasi o'rtasidagi farq nima? Qachon Spearman afzalroq?

### Savol 5.12 · 🔴 murakkab · *Kod tahlili / Tuzoq*
`x = np.arange(0, 11)` va `y = (x - 5) ** 2` uchun Pearson korrelyatsiyasi nechaga teng? Bu 'bog'liqlik yo'q' deganimi?

### Savol 5.13 · 🔴 murakkab · *Nazariy*
Muzqaymoq sotuvi va suvga cho'kish orasida $r = 0.63$ chiqdi, lekin faqat issiq kunlar (`harorat >= 28`) ichida $r = 0.17$ ga tushdi. Bu hodisa nima deyiladi?

### Savol 5.14 · 🔴 murakkab · *Nazariy*
Eksponensial (kuchli o'ngga og'gan) kutish vaqti taqsimotida Tukey (1.5·IQR) qoidasi juda ko'p outlier topdi. Nima uchun va ularni o'chirish to'g'rimi?

### Savol 5.15 · 🔴 murakkab · *Kod tahlili / Tuzoq*
260 qatorli `yetkazish_soat` ustunining `describe()` natijasi: `count=230, mean=7.9, std=21.4, min=-2.0, 50%=2.4, max=168.0`. Undagi 3 ta muammoni ayting.

---

## 6-bo'lim. Matplotlib bilan vizualizatsiya

### Savol 6.1 · 🟢 oson · *Nazariy*
Qaysi savolga qaysi grafik mos keladi: 1) vaqt bo'yicha o'zgarish; 2) kategoriyalarni taqqoslash; 3) bitta sonli ustun taqsimoti; 4) ikki sonli ustun bog'liqligi?

### Savol 6.2 · 🟢 oson · *Amaliy kod*
`fig, ax = plt.subplots()` yordamida bir grafikda `s2025` (to'liq chiziq, `marker='o'`) va `s2024` (punktir `'--'`, `marker='s'`) chiziqlarini sarlavha, o'q nomlari va legenda bilan chizing.

### Savol 6.3 · 🟢 oson · *Amaliy kod*
Grafikka yillik o'rtacha darajada gorizontal punktir chiziq (`axhline`) va maksimal nuqtaga strelkali izoh (`annotate`) qo'shing.

### Savol 6.4 · 🟢 oson · *Amaliy kod*
`df['shahar'].value_counts()` ni **saralangan gorizontal bar** (`barh`) qilib chizing (eng kattasi tepada) va har ustunga raqam yozing (`bar_label`).

### Savol 6.5 · 🟢 oson · *Nazariy*
Nima uchun bar chartda $y$ o'qini `0` dan boshlamaslik (masalan `ylim(100, 450)`) vizual yolg'on hisoblanadi?

### Savol 6.6 · 🟠 o'rta · *Amaliy kod*
Har bir shahar bo'yicha `ball`ning o'rtachasi (`mean`) va standart chetlanishini (`std`) xato chiziqlari (`yerr=`, `capsize=6`) bilan bar chartda tasvirlang.

### Savol 6.7 · 🟠 o'rta · *Kod tahlili / Tuzoq*
Nima uchun `plt.show()` dan **keyin** `plt.savefig('rasm.png')` chaqirilsa bo'sh oq rasm saqlanadi? To'g'ri usul qanday?

### Savol 6.8 · 🟠 o'rta · *Amaliy kod*
`df['boy']`, `df['ball']` va rang sifatida `df['telefon_min']` dan foydalanib, `colorbar`li scatter plot chizing.

### Savol 6.9 · 🟠 o'rta · *Amaliy kod*
2×2 panelli dashboard (`plt.subplots(2, 2, figsize=(11, 7))`) yarating va har bir panelga mos sarlavha qo'yib, ular ustma-ust tushmasligini ta'minlang.

### Savol 6.10 · 🟠 o'rta · *Amaliy kod*
`df['uyqu']` ustunida `NaN` bor. `ax.boxplot(df['uyqu'])` chizilganda quti ko'rinmay qolmasligi uchun nima qilish kerak?

### Savol 6.11 · 🟠 o'rta · *Amaliy kod*
5 ta fakultet ichidan faqat yetakchisini `'orangered'`, qolgan 4 tasini `'lightsteelblue'` rangda kamayish tartibida bar chart qiling.

### Savol 6.12 · 🟠 o'rta · *Amaliy kod*
Vaqt qatorida ma'lum vaqt oralig'idagi (masalan, hujum soatlari) anomaliyani fondagi rangli polosa bilan ajratib ko'rsatish uchun qaysi funksiya ishlatiladi?

### Savol 6.13 · 🔴 murakkab · *Amaliy kod*
Katta hajmli (4 000+ nuqta) scatter plotda nuqtalar bir-birini to'liq bosib qo'yishi (overplotting) muammosini kamaytirish uchun qaysi 2 parametrni sozlaysiz?

### Savol 6.14 · 🔴 murakkab · *Nazariy*
Yomon grafikni tuzatish (makeover) da e'tibor beriladigan 5 ta asosiy prinsipni sanab bering.

### Savol 6.15 · 🔴 murakkab · *Amaliy kod*
Pie chartda `Depression` ustunining `Yes`/`No` foizlarini 1 xona aniqlik bilan ko'rsating va chapdagi ortiqcha y-yorliqni olib tashlang.

---

## 7-bo'lim. Seaborn bilan vizualizatsiya

### Savol 7.1 · 🟢 oson · *Nazariy*
Seaborn nima uchun **tidy (uzun)** formatdagi jadvalni talab qiladi? Keng (wide) jadvalni qanday tayyorlaysiz?

### Savol 7.2 · 🟢 oson · *Amaliy kod*
`talaba` jadvalida `oqish_soati` ($x$) va `ball` ($y$) uchun `jins` bo'yicha ranglangan scatter plot chizing.

### Savol 7.3 · 🟢 oson · *Amaliy kod*
`oqish_soati` uchun 20 ta ustunli histogramma va ustiga silliq zichlik chizig'ini (`kde`) chizing.

### Savol 7.4 · 🟢 oson · *Nazariy*
`sns.kdeplot` va `sns.violinplot` da `cut=0` va `common_norm=False` parametrlari nima vazifa bajaradi?

### Savol 7.5 · 🟢 oson · *Amaliy kod*
`ota_ona_talimi` ustuni bo'yicha gorizontal `countplot` chizing (eng ko'pi tepada, raqamlar bilan).

### Savol 7.6 · 🟠 o'rta · *Kod tahlili / Tuzoq*
1000 qatorli `talaba` jadvalida `countplot` chizilganda ustunlar yig'indisi 909 chiqdi. Qolgan 91 ta talaba qayoqqa ketdi va buni qanday tuzatasiz?

### Savol 7.7 · 🟠 o'rta · *Nazariy*
`boxplot`, `violinplot` va `swarmplot` qaysi holatlarda bir-biridan afzal? Nima uchun 1000+ nuqtada `swarmplot` ishlatilmaydi?

### Savol 7.8 · 🟠 o'rta · *Amaliy kod*
`ruhiy_toifa` bo'yicha `ball` uchun violinplot ustiga 90 talabalik namunaning `swarmplot`ini qo'shing.

### Savol 7.9 · 🟠 o'rta · *Amaliy kod*
9 ta sonli ustunning korrelyatsiya matritsasini **yuqori uchburchagi yashirilgan** va to'g'ri ikki tomonlama palitrali heatmapda chizing.

### Savol 7.10 · 🟠 o'rta · *Nazariy*
Seaborn'da **axes-level** (`histplot`, `boxplot`, `regplot`, `heatmap`) va **figure-level** (`displot`, `catplot`, `lmplot`, `pairplot`) funksiyalarning asosiy farqi nima?

### Savol 7.11 · 🟠 o'rta · *Amaliy kod*
`lmplot` yordamida `oqish_soati` va `ball` bog'liqligini `ish` (`Yes`/`No`) bo'yicha ikki alohida regressiya chizig'i bilan tasvirlang.

### Savol 7.12 · 🟠 o'rta · *Amaliy kod*
`ruhiy_holat` (1–10 tartiblangan baho) bo'yicha o'rtacha `ball` trendini 95% ishonch oralig'i bilan `pointplot`da chizing. Ikki guruhning ishonch oralig'i ustma-ust tushsa nimani anglatadi?

### Savol 7.13 · 🔴 murakkab · *Amaliy kod*
`sns.pairplot` yordamida `['oqish_soati', 'netflix', 'ball']` ustunlarining takrorlanmaydigan (faqat pastki uchburchak) regressiya juft grafiklarini chizing.

### Savol 7.14 · 🔴 murakkab · *Amaliy kod*
`displot` yordamida `oqish_soati` histogrammasini `internet` sifati (`Poor`, `Average`, `Good`) bo'yicha 3 ta alohida panelda chizing.

### Savol 7.15 · 🔴 murakkab · *Nazariy*
Diskret qiymatli `ruhiy_holat` (1, 2, ..., 10) uchun `regplot` chizganda nima uchun `x_jitter=0.2` qo'shish foydali?

---

## 8-bo'lim. Machine Learning asoslari (scikit-learn)

### Savol 8.1 · 🟢 oson · *Nazariy*
**Supervised** (nazoratli) va **Unsupervised** (nazoratsiz) o'rganish farqi nima? Regressiya va klassifikatsiyaga bittadan misol keltiring.

### Savol 8.2 · 🟢 oson · *Amaliy kod*
`X` va `y` ni 80% train va 20% test qismlariga `random_state=42` bilan ajrating (klassifikatsiyada sinflar nisbatini saqlab).

### Savol 8.3 · 🟢 oson · *Nazariy*
**Overfitting** (haddan tashqari moslashish) va **Underfitting** (yetarlicha o'rganmaslik) qanday aniqlanadi?

### Savol 8.4 · 🟢 oson · *Nazariy*
Nima uchun `StandardScaler` yoki `SimpleImputer` ni `train_test_split` dan **oldin** butun datasetda `fit_transform()` qilish xato hisoblanadi?

### Savol 8.5 · 🟢 oson · *Amaliy kod*
`LinearRegression` modelini o'qitib, test to'plamida `MAE`, `RMSE` va `R2` metrikalarini hisoblang.

### Savol 8.6 · 🟠 o'rta · *Nazariy*
Sinflar nomutanosib bo'lganda (masalan 95% sog'lom, 5% kasal) nima uchun faqat **Accuracy** metrikasiga ishonish xavfli? Qaysi metrikalar kerak?

### Savol 8.7 · 🟠 o'rta · *Nazariy*
**Precision** va **Recall** formulalari va amaliy farqi nima? Tibbiy skriningda qaysi biri muhimroq?

### Savol 8.8 · 🟠 o'rta · *Amaliy kod*
Sonli ustunlar uchun `SimpleImputer(median) + StandardScaler`, kategoriyali ustunlar uchun `SimpleImputer(most_frequent) + OneHotEncoder(handle_unknown='ignore')` ni bitta `ColumnTransformer`ga jamlang.

### Savol 8.9 · 🟠 o'rta · *Nazariy*
`OneHotEncoder` da `handle_unknown='ignore'` parametri nima uchun kerak?

### Savol 8.10 · 🟠 o'rta · *Amaliy kod*
5-qatlamli **Cross-Validation** (`cross_val_score`) yordamida `Pipeline`ning o'rtacha F1 ballini hisoblang.

### Savol 8.11 · 🟠 o'rta · *Nazariy*
Chiziqli modellarda (`LinearRegression`, `LogisticRegression`, `KNN`, `SVM`) nima uchun `StandardScaler` muhim, lekin daraxt modellari (`DecisionTree`, `RandomForest`) uchun unchalik shart emas?

### Savol 8.12 · 🟠 o'rta · *Amaliy kod*
Klassifikatsiya modeli uchun `confusion_matrix` va `classification_report` chiqaring.

### Savol 8.13 · 🔴 murakkab · *Nazariy*
**Ridge (L2)** va **Lasso (L1)** regulyarizatsiyasi nimasi bilan farq qiladi? Qaysi biri keraksiz belgilarni (feature selection) 0 ga tushira oladi?

### Savol 8.14 · 🔴 murakkab · *Nazariy*
**MAE** va **RMSE** metrikalari o'rtasidagi farq nima? Katta outlier xatolarni qattiqroq jazolash kerak bo'lsa qaysi biri tanlanadi?

### Savol 8.15 · 🔴 murakkab · *Amaliy kod*
O'qitilgan `RandomForestClassifier` ichidan eng muhim top-5 xususiyatni (feature importance) `Series` ko'rinishida kamayish tartibida chiqaring.
