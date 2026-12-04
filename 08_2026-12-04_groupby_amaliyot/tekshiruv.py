"""
Amaliyot 10 («Superstore») -- avtomatik tekshiruv moduli.

Notebook ichida:
    from tekshiruv import tekshir, natija
    tekshir('1.1', kat)          # har topshiriqdan keyin
    natija()                     # oxirida -- umumiy natija

Bu faylni o'zgartirmang. To'g'ri javoblar faylda ochiq holda emas,
faqat SHA-256 xesh ko'rinishida saqlangan.
"""
import hashlib

import numpy as np
import pandas as pd

_TUZ = "DA-amaliyot10-superstore-2026"

BALL = {
    '0.1': 4,
    '1.1': 5,
    '1.2': 5,
    '1.3': 5,
    '2.1': 6,
    '2.2': 4,
    '2.3': 5,
    '3.1': 6,
    '3.2': 4,
    '4.1': 6,
    '4.2': 5,
    '4.3': 5,
    '5.1': 6,
    '5.2': 4,
    '6.1': 5,
    '6.2': 4,
    '7.1': 5,
    '7.2': 6,
}
_JAVOBLAR = {
    '0.1': 'aad3126f84fdbacc8fe5b305af350ae86311e8bd900479c3c3b1466779bfe32e',
    '1.1': 'e7c39bbf785e679f3367dd0fd23a2687fd08731f91ce6f96cde39aaaf56150ff',
    '1.2': '59ee6aa917a68aa687fd3daf4b928901c8b9ffe8d32976f14914229ef21b82be',
    '1.3': 'f6dcfe96c071c725315c64189100854e75390db02fb94b965614156b3bb733bb',
    '2.1': 'd940c4c50494f46059a5c1bce39e4f31c72936e1a965a5a4bb9bac3c5107ff2c',
    '2.2': '2b51cd88688fb79c94929032d80702eddc879e166260f4b18f3ef31839e2da11',
    '2.3': '69989a82a1cc29f2552ba4b1bf60bf0f26ca84e0d73f305392225d6ec184799c',
    '3.1': 'a9d8af07f7a80c1d818ec0dd4d5f23e534c2e4f42cb6e2b8405e2ece00c572db',
    '3.2': 'aed56c7d2f74a408d2baa460c64f3f6e833cf420a1f550d26a6e463d4919903d',
    '4.1': 'f01a8ed9162ec069a2b25cc56ef8f9a5230352a528566bde3d101ed50ab2088b',
    '4.2': 'f326f77bd4db3571e7fea7ac81a77869919ecf9548a715e24780d41821a76b38',
    '4.3': '711f622a09547bbf977fa5d26f5510f7e52aa920d826a2bf976a24e15fdf3e4f',
    '5.1': '2dd4c5d486e5bd4e0dd523be704e8b094d9151b31fc3a3cd09496b3ce7857fdd',
    '5.2': '8eb2960009c6a6d519c04ebd28470347841794fab80add1e94dd0295a448128b',
    '6.1': '3f3b267f31edef32e3be608e25ec263c347e4cddc2354d63d8f7a5354779d0f1',
    '6.2': '329d132017aabcc604366b6ae9ae601c72284c4302344a240ce24480ab86d279',
    '7.1': 'e78f5214b1a22b3843157b7ce9d6656894a165e894b207c573839134aa85506e',
    '7.2': '069fd8de722779bf45b4bcb5b0360290be9d66e21c7db611deea24d4145492ae',
}
_XABAR = {
    '1.2': 'c47250f465cfefcddd87278f7ef77109883fb812f64708901b058d582d4e073906747e3e858322cff5b52668a52641be3eda2c03d351b6841931f3d0eed3d9fda028e4600c3fa9dec5',
    '1.3': 'b6539de5f44391b51fad983d2ba6f084ac01a83cbf57b1e7adec2d236cfcae5e0344104b13dae4464918ca566c85993bd7a9a9b1d38a2cb5f973748da61000de82ace8b4c24e2f145d8401903e1b35307b4d68eeff1c5571a4e0b6d4',
    '3.2': '577ac006191aff23423e182aff857e42db37b7e4a34ed7b1f92a706e6acfde4126086978b751e3183758c63ebe8004ee155decdfdda5cc474c2f4e570c5f0dc965cb34d412',
    '4.3': 'e62747167221e5d8a96151184db19c8fe66e2884f31824a08e10ee9b1611ab98c40a351aa513d894d518395f1901b9dbb32c2cb5f72b7441e370219c447cf5fa6ca473ca7aedcfda20124aaa63c0a66f66741cf768dc933ade07a9be8316fa4b',
    '5.1': '671f603619e99fc9a4e9bf9cbf2182a0aa84ed77545e5fc77abe5049ae0d157abc3764cb79795a4ffbb6db9212fd157b21d98624f84365829e6330fa17fecad9418c7e0a56189b3b47',
}

_MASLAHAT = {
    '0.1': "Faylni encoding='latin1' bilan o'qing va hech narsani o'chirmang.",
    '1.1': "df.groupby('kategoriya')[['savdo', 'foyda']].sum()",
    '1.2': "rentabellik = foyda / savdo * 100 (foizda!); eng kichigi -- idxmin().",
    '1.3': "qatorlar -- 'size', buyurtmalar -- buyurtma_id ning 'nunique'; guruhlash 'region' bo'yicha.",
    '2.1': "groupby('tur'); funksiyalar: savdo -> sum, foyda -> sum, chegirma -> mean, buyurtma_id -> nunique.",
    '2.2': "tur jadvalidan jami_foyda < 0 bo'lgan qatorlarning indeksini ro'yxatga oling.",
    '2.3': "df.groupby(['region', 'kategoriya'])['foyda'].sum(), keyin idxmin().",
    '3.1': "Guruhlash 'chegirma' bo'yicha; zarar_ulushi = lambda s: (s < 0).mean().",
    '3.2': "Guruhlash 'region' bo'yicha; ortacha_chegirma ustunining idxmax() qiymati.",
    '4.1': "kat_ortacha = groupby('kategoriya')['savdo'].transform('mean'); shart: savdo >= 10 * kat_ortacha.",
    '4.2': "mijoz_jami = groupby('mijoz')['savdo'].transform('sum'); shart >= 10000; noyob mijozlar -- nunique().",
    '4.3': "vip ni 'mijoz' bo'yicha guruhlang (jami_savdo, jami_foyda) va jami_savdo bo'yicha KAMAYISH tartibida saralang.",
    '5.1': "df.groupby('shtat').filter(lambda g: g['foyda'].sum() < 0)",
    '5.2': "df.groupby('tur').filter(lambda g: g['chegirma'].mean() > 0.25)",
    '6.1': "df.groupby(df['sana'].dt.month)['savdo'].sum(); eng kattasi -- idxmax().",
    '6.2': "df.groupby(df['sana'].dt.year)[['savdo', 'foyda']].sum(); osish_% = pct_change() * 100.",
    '7.1': "pd.crosstab(df['segment'], df['yetkazish'], normalize='index') * 100",
    '7.2': "pivot_table(index='region', columns='kategoriya', values='foyda', aggfunc='sum', "
           "margins=True, margins_name='Jami')",
}

_holat = {}


class _Xato(Exception):
    """Natija tuzilishidagi xato -- talabaga tushunarli xabar bilan."""


# ----------------------------------------------------------------------
# yordamchi funksiyalar
def _xesh(vazifa, kanon):
    return hashlib.sha256(f"{_TUZ}|{vazifa}|{kanon}".encode("utf-8")).hexdigest()


def _oqim(vazifa, kanon, n):
    kalit, i = b"", 0
    while len(kalit) < n:
        kalit += hashlib.sha256(f"{_TUZ}#{vazifa}#{kanon}#{i}".encode("utf-8")).digest()
        i += 1
    return kalit[:n]


def _shifrla(matn, vazifa, kanon):
    b = matn.encode("utf-8")
    return bytes(x ^ y for x, y in zip(b, _oqim(vazifa, kanon, len(b)))).hex()


def _och(hexmatn, vazifa, kanon):
    b = bytes.fromhex(hexmatn)
    return bytes(x ^ y for x, y in zip(b, _oqim(vazifa, kanon, len(b)))).decode("utf-8", "replace")


def _r(x, n=0):
    v = float(x)
    if n == 0:
        return str(int(round(v)))
    s = f"{v:.{n}f}"
    return "0." + "0" * n if s.startswith("-0.") and float(s) == 0 else s


def _shart(ok, xabar):
    if not ok:
        raise _Xato(xabar)


def _turi(obj, tur, nom):
    _shart(isinstance(obj, tur), f"`{nom}` {tur.__name__} bo'lishi kerak, sizda esa {type(obj).__name__}.")


def _ustunlar(jadval, kerak, nom):
    yoq = [u for u in kerak if u not in jadval.columns]
    _shart(not yoq, f"`{nom}` jadvalida {yoq} ustun(lar)i yo'q. Ustunlar nomini topshiriqdagidek yozing.")


def _qator(jadval, qiymat):
    mos = [i for i in jadval.index if np.isclose(float(i), qiymat)]
    _shart(len(mos) == 1, f"Jadval indeksida {qiymat} qiymati topilmadi.")
    return jadval.loc[mos[0]]


# ----------------------------------------------------------------------
# har topshiriq uchun "kanonik" ko'rinish (javobning o'zi emas, undan olingan qisqa satr)
def _k_0_1(xom):
    _turi(xom, pd.DataFrame, 'xom')
    return f"{xom.shape[0]}x{xom.shape[1]}"


def _k_1_1(kat):
    _turi(kat, pd.DataFrame, 'kat')
    _ustunlar(kat, ['savdo', 'foyda'], 'kat')
    _shart(len(kat) == 3, f"`kat` da 3 ta qator (kategoriya) bo'lishi kerak, sizda {len(kat)} ta.")
    return ";".join(f"{i}:{_r(kat.loc[i, 'savdo'])}:{_r(kat.loc[i, 'foyda'])}" for i in sorted(kat.index))


def _k_1_2(kat, eng_past):
    _turi(kat, pd.DataFrame, 'kat')
    _ustunlar(kat, ['rentabellik'], 'kat')
    _shart(eng_past in kat.index, "`eng_past` -- kategoriya NOMI bo'lishi kerak (masalan, idxmin() natijasi).")
    return f"{eng_past}|{_r(kat.loc[eng_past, 'rentabellik'], 1)}"


def _k_1_3(reg):
    _turi(reg, pd.DataFrame, 'reg')
    _ustunlar(reg, ['qatorlar', 'buyurtmalar', 'mahsulot_buyurtmada'], 'reg')
    return ";".join(f"{i}:{_r(reg.loc[i, 'qatorlar'])}:{_r(reg.loc[i, 'buyurtmalar'])}" for i in sorted(reg.index))


def _k_2_1(tur):
    _turi(tur, pd.DataFrame, 'tur')
    kerak = ['jami_savdo', 'jami_foyda', 'ortacha_chegirma', 'buyurtmalar']
    _shart(list(tur.columns) == kerak, f"`tur` ustunlari aynan shu tartibda bo'lishi kerak: {kerak}")
    _shart(tur['jami_foyda'].is_monotonic_increasing, "Jadval jami_foyda bo'yicha O'SISH tartibida saralanishi kerak.")
    return (f"{len(tur)}|{tur.index[0]}|{tur.index[-1]}|{_r(tur['jami_savdo'].sum())}|{_r(tur['jami_foyda'].sum())}"
            f"|{_r(tur['ortacha_chegirma'].mean(), 3)}|{_r(tur['buyurtmalar'].sum())}")


def _k_2_2(zararli):
    _shart(isinstance(zararli, (list, tuple, pd.Index, np.ndarray)), "`zararli` -- turlar nomlari ro'yxati bo'lishi kerak.")
    return ",".join(sorted(map(str, zararli)))


def _k_2_3(eng_yomon):
    _shart(isinstance(eng_yomon, tuple) and len(eng_yomon) == 2,
           "`eng_yomon` -- (region, kategoriya) juftligi bo'lishi kerak (idxmin() natijasi).")
    return "|".join(map(str, eng_yomon))


def _k_3_1(cheg):
    _turi(cheg, pd.DataFrame, 'cheg')
    _ustunlar(cheg, ['soni', 'ortacha_foyda', 'zarar_ulushi'], 'cheg')
    _shart(len(cheg) == 12, f"Chegirmaning 12 xil qiymati bo'lishi kerak, sizda {len(cheg)} ta guruh.")
    return (f"{_r(cheg['soni'].sum())}|{_r(_qator(cheg, 0.0)['ortacha_foyda'], 1)}"
            f"|{_r(_qator(cheg, 0.3)['zarar_ulushi'], 2)}|{_r(_qator(cheg, 0.5)['zarar_ulushi'], 2)}")


def _k_3_2(saxiy):
    _turi(saxiy, str, 'saxiy')
    return saxiy


def _k_4_1(df, katta):
    _turi(df, pd.DataFrame, 'df')
    _turi(katta, pd.DataFrame, 'katta')
    _ustunlar(df, ['kat_ortacha'], 'df')
    _shart(df['kat_ortacha'].notna().all() and len(df['kat_ortacha']) == len(df),
           "`kat_ortacha` har bir qatorda bo'lishi kerak -- transform ishlating.")
    return f"{len(katta)}|{_r(katta['savdo'].sum())}"


def _k_4_2(vip_soni):
    _shart(isinstance(vip_soni, (int, np.integer)), "`vip_soni` -- butun son (noyob mijozlar soni) bo'lishi kerak.")
    return str(int(vip_soni))


def _k_4_3(vip_jadval, top_mijoz):
    _turi(vip_jadval, pd.DataFrame, 'vip_jadval')
    _ustunlar(vip_jadval, ['jami_savdo', 'jami_foyda'], 'vip_jadval')
    _shart(vip_jadval['jami_savdo'].is_monotonic_decreasing, "`vip_jadval` jami_savdo bo'yicha KAMAYISH tartibida bo'lsin.")
    _shart(top_mijoz in vip_jadval.index, "`top_mijoz` -- mijozning ismi bo'lishi kerak.")
    return f"{len(vip_jadval)}|{top_mijoz}|{_r(vip_jadval.loc[top_mijoz, 'jami_foyda'])}"


def _k_5_1(zarar_shtat):
    _turi(zarar_shtat, pd.DataFrame, 'zarar_shtat')
    _ustunlar(zarar_shtat, ['shtat', 'foyda'], 'zarar_shtat')
    return f"{zarar_shtat['shtat'].nunique()}|{len(zarar_shtat)}|{_r(zarar_shtat['foyda'].sum())}"


def _k_5_2(chegirmali):
    _turi(chegirmali, pd.DataFrame, 'chegirmali')
    _ustunlar(chegirmali, ['tur'], 'chegirmali')
    return ",".join(sorted(map(str, chegirmali['tur'].unique()))) + f"|{len(chegirmali)}"


def _k_6_1(oylik, eng_yaxshi_oy):
    _turi(oylik, pd.Series, 'oylik')
    _shart(len(oylik) == 12, f"`oylik` da 12 ta oy bo'lishi kerak, sizda {len(oylik)} ta.")
    return f"{int(eng_yaxshi_oy)}|{_r(oylik.sum())}|{_r(oylik.min())}"


def _k_6_2(yillik):
    _turi(yillik, pd.DataFrame, 'yillik')
    _ustunlar(yillik, ['savdo', 'foyda', 'osish_%'], 'yillik')
    return f"{len(yillik)}|{_r(yillik['osish_%'].iloc[-1], 1)}|{_r(yillik['foyda'].sum())}"


def _k_7_1(yetk):
    _turi(yetk, pd.DataFrame, 'yetk')
    _shart(yetk.shape == (3, 4), f"`yetk` 3 qator (segment) va 4 ustun (yetkazish) bo'lishi kerak, sizda {yetk.shape}.")
    _shart(np.allclose(yetk.sum(axis=1), 100), "Har qator yig'indisi 100 bo'lishi kerak: normalize='index' va * 100.")
    return ";".join(f"{i}/{j}:{_r(yetk.loc[i, j], 1)}" for i in sorted(yetk.index) for j in sorted(yetk.columns))


def _k_7_2(xarita):
    _turi(xarita, pd.DataFrame, 'xarita')
    _shart('Jami' in xarita.index and 'Jami' in xarita.columns, "margins=True va margins_name='Jami' bo'lishi kerak.")
    ichki = xarita.drop(index='Jami', columns='Jami')
    return f"{xarita.shape}|{_r(xarita.loc['Jami', 'Jami'])}|{_r(ichki.min().min())}|{_r(ichki.max().max())}"


_KANON = {k.replace('_k_', '').replace('_', '.'): f for k, f in list(globals().items()) if k.startswith('_k_')}


def _kanon(vazifa, *obyektlar):
    return _KANON[vazifa](*obyektlar)


# ----------------------------------------------------------------------
def tekshir(vazifa, *obyektlar):
    """Topshiriq natijasini tekshiradi: tekshir('1.1', kat)."""
    vazifa = str(vazifa)
    if vazifa not in _KANON:
        print(f"⚠️ '{vazifa}' degan topshiriq yo'q. Mavjudlari: {', '.join(_KANON)}")
        return False
    ball = BALL.get(vazifa, 0)
    try:
        kanon = _kanon(vazifa, *obyektlar)
    except _Xato as e:
        _holat[vazifa] = False
        print(f"❌ {vazifa} · Natija tuzilishi noto'g'ri: {e}")
        return False
    except Exception as e:
        _holat[vazifa] = False
        print(f"❌ {vazifa} · Tekshirishda xato ({type(e).__name__}: {e}).\n💡 Maslahat: {_MASLAHAT[vazifa]}")
        return False

    if _xesh(vazifa, kanon) == _JAVOBLAR.get(vazifa):
        _holat[vazifa] = True
        print(f"✅ {vazifa} · To'g'ri! 👍  (+{ball} ball)")
        if vazifa in _XABAR:
            print("   " + _och(_XABAR[vazifa], vazifa, kanon))
        return True
    _holat[vazifa] = False
    print(f"❌ {vazifa} · Hali to'g'ri emas.\n💡 Maslahat: {_MASLAHAT[vazifa]}")
    return False


def natija():
    """Barcha topshiriqlar bo'yicha joriy natijani chiqaradi."""
    jami = sum(BALL.values())
    olingan = 0
    print(f"{'Topshiriq':<11}{'Holat':<16}{'Ball':>6}")
    print("-" * 33)
    for v in _KANON:
        h = _holat.get(v)
        b = BALL.get(v, 0) if h else 0
        olingan += b
        belgi = "✅ to'g'ri" if h else ("❌ noto'g'ri" if h is False else "— tekshirilmagan")
        print(f"{v:<11}{belgi:<16}{b:>3} / {BALL.get(v, 0)}")
    print("-" * 33)
    print(f"Avtomatik tekshiruv: {olingan} / {jami} ball")
    print("Direktorga hisobot va ✍️ savollar o'qituvchi tomonidan alohida baholanadi.")
    return olingan
