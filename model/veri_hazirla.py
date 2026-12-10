import glob
import json
import os
import sys
import warnings
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import skew, kurtosis

ANA_KLASOR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMIZ = os.path.join(ANA_KLASOR, "data", "clean_B")
ARIZALI = os.path.join(ANA_KLASOR, "data", "faulty")
SPLIT = os.path.join(ANA_KLASOR, "split.csv")
CIKTI = os.environ.get("VERI_KLASORU") or os.path.join(ANA_KLASOR, "data", "model")   # adim_duyarlilik.py başka klasör verir

# ============================================================================
# AYARLAR
# ============================================================================
DT = 0.1                 # 10 Hz
PENCERE = 300            # 30 s  (BİZİM KARARIMIZ: başlangıç değeri; 10 s ve 60 s de denenecek)
ADIM = int(os.environ.get("ADIM_S", 5)) * 10   # 5 s (BİZİM KARARIMIZ); diğer adımlar: adim_duyarlilik.py
DL_KAYDET = os.environ.get("DL_KAYDET", "1") == "1"   # adim_duyarlilik.py derin öğrenme dizilerini kaydetmez
DL_SEYREKLESTIR = 5      # derin öğrenme için her 5. satır (2 Hz): sensörler zaten 0.2–1 s'de güncelleniyor
KAT_SAYISI = 5           # eğitim sürüşlerinde sürüş bazında 5 katlı çapraz doğrulama
SEED = 42

V_BAT, I_BAT, T_BAT, SOC = "Battery Voltage [V]", "Battery Current [A]", "Battery Temperature [°C]", "SoC [%]"
ISI_P, ISTENEN = "Heating Power LIN [W]", "Requested Heating Power [W]"
ISI_V, ISI_I = "Heater Voltage [V]", "Heater Current [A]"
GIRIS, CIKIS = "Temperature Coolant Heater Inlet [°C]", "Temperature Coolant Heater Outlet [°C]"
DEBI, HIZ, DIS = "Coolant Volume Flow +500 [l/h]", "Velocity [km/h]", "Ambient Temperature [°C]"

# Modele girecek ham sinyaller. Etiket sütunları (ariza, ariza_tipi, ...) KESİNLİKLE girmez.
# Kabin sıcaklığı alınmadı: arızalar onu değiştirmiyor (sınırlılık), model bu tutarsızlığı kullanmasın
HAM = [V_BAT, I_BAT, T_BAT, SOC, ISI_P, ISTENEN, ISI_V, ISI_I, GIRIS, CIKIS, DEBI, HIZ, DIS]

# Satır bazında yeni sütunlar (kalıntılar) — her biri sağlam veride doğrulanmış bir fizik ilişkisi
# risk: "dusuk" = arıza eklerken kullanılmayan ilişki; "riskli" = arıza enjeksiyonundaki sabitle aynı
YENI = {
    "bat_guc":           "dusuk",   # V·I [Tez-B Eq 3.8] — bağlam bilgisi
    "gerilim_farki":     "dusuk",   # V_ısıtıcı − V_bat: aynı hattaki iki sensör (oran 1.007 doğrulandı)
    "isitici_VI_farki":  "dusuk",   # V_ısıtıcı·I_ısıtıcı − P [Eq 3.8] (oran 0.999, inspect_signals)
    "isitici_guc_farki": "dusuk",   # istenen − gerçek güç [Meckel Eq 3: sağlıklıdan sapma] (check_heater)
    "su_isinmasi":       "dusuk",   # T_çıkış − T_giriş: iki ham sinyalin farkı
}
# Bir SABİTE bağlı kalıntılar (K, Q, beklenen direnç). VERİ SIZINTISI olmasın diye burada HESAPLANMAZ:
# sabitler her katta yalnızca o katın eğitim pencerelerinden öğrenilmeli → model kodunda ortak.py/fizik_ekle().
# Burada yalnızca yapı taşları kaydedilir (yardımcı sütunlar, modele doğrudan girmez):
#   su_isinmasi_farki__ort = su_isinmasi__ort − isitici_guc_pozitif__ort / K   [Tez-O Eq 4.26]   (riskli)
#   soc_farki              = soc_degisim − 100·akim_Ah / Q                      [Tez-B Eq 3.26]   (düşük risk)
#   direnc_orani           = vi_egimi / (a·T_bat + b)                           [Rint]            (riskli)
KAT_BAGIMLI = {"su_isinmasi_farki__ort": "riskli", "soc_farki": "dusuk", "direnc_orani": "riskli"}
YARDIMCI = ["isitici_guc_pozitif__ort", "soc_degisim", "akim_Ah", "vi_egimi", "soc_degisim_5dk", "akim_Ah_5dk"]

# UZUN GEÇMİŞ ÖZELLİKLERİ — pencerenin bitişinden GERİYE doğru son 5 dakikaya bakar (yalnızca geçmiş veri;
# araçta o anda elde olan bilgi). Gerekçe: zor_analiz.py → 30 s pencerede sürüklenme sabit kayma gibi görünüyor
# (30 s'deki artış k·30 s gürültünün altında), takılı sensör de sağlam sensörden ayırt edilemiyor.
# BİZİM KARARIMIZ: 5 dk (3000 satır). Sürüşün ilk 5 dakikasında eldeki geçmiş kullanılır (en az 30 s, pencere
#   boyu) — böylece boş değer oluşmaz; "boş = sürüş başı = sağlam" gibi bir kısayol öğrenilemez.
#   gerilim_farki__egim_5dk  V_ısıtıcı − V_bat farkının 5 dk eğimi [V/s]. Aynı hattaki iki sensör: sabit kaymada
#                            fark sabit kalır (eğim ≈ 0), sürüklenmede zamanla büyür [Wang §2.3: x + k·t]
#   soc_farki_5dk            5 dk'da ΔSoC − 100·∫I dt / Q [Tez-B Eq 3.26]. Akım sensörü hatası 30 s'de küçük,
#                            5 dk'da birikir. Q kata bağlı → ortak.py/fizik_ekle() hesaplar (yapı taşları YARDIMCI'da)
#   <sensör>__degismeden_s   V, I, T için değerin son değiştiği andan beri geçen süre [s], en fazla 300 s
#                            [Wang §2.3: takılma x̂ = x(t0) → değer hiç değişmez]
GECMIS = 3000
DEGISMEDEN = [V_BAT, I_BAT, T_BAT]
UZUN = [f"{kn}__degismeden_s" for kn in DEGISMEDEN] + ["gerilim_farki__egim_5dk"]
UZUN_KAT_BAGIMLI = ["soc_farki_5dk"]

# SÜRÜKLENME ÖZELLİKLERİ — zor_analiz.py bulgusu (XGBoost, ham+fizik+gecmis, 5 kat): sürüklenme çoğu zaman fark
# ediliyor (L = 0.5'te alarm %88) ama SABİT KAYMA ile karıştırılıyor (yanlış tahminlerin %52'si; arıza 15 dk'dan
# uzun sürünce doğru oran 0.01). İkisinde de sensör "olması gerekenden farklı" okur. Farkları:
#   sabit kayma: sapma bir anda gelir, sonra SABİT kalır      [Wang: x̂ = x + C]
#   sürüklenme:  sapma sıfırdan başlar, zamanla BÜYÜR          [Wang §2.3: x̂ = x + k·t]
# 5 dk'lık eğim bu büyümeyi göremeyecek kadar kısa (ör. L = 0.2, aralık 10 V → 5 dk'da yalnızca 0.12 V).
# BİZİM KARARIMIZ: 15 ve 30 dk. Sürüş başında eldeki geçmiş kullanılır (uzun geçmişle aynı kural, boş değer yok).
#   gerilim_farki__egim_{15,30}dk  V_ısıtıcı − V_bat farkının 15/30 dk eğimi [V/s]
#                                  sürüklenmede 5/15/30 dk eğimleri birbirine yakın (düzgün rampa); sabit kaymada
#                                  sıçrama uzun pencerenin içindeyse uzun eğim büyük, kısa eğim ≈ 0 (tutarsız)
#   gerilim_farki__fark_{15,30}dk  (son 30 s ortalaması) − (15/30 dk önceki 30 s ortalaması) [V]
#                                  sürüş daha kısaysa sürüşün ilk 30 s'si kullanılır
#   soc_farki_{15,30}dk            15/30 dk'da ΔSoC − 100·∫I dt / Q [Tez-B Eq 3.26]; akım sürüklenmesinde hata
#                                  zamanın karesiyle birikir. Q kata bağlı → ortak.py/fizik_ekle() hesaplar
# Ayrı bir özellik grubu ("suruklenme"): eski setler (ham+fizik+gecmis) birebir aynı kalır → önce/sonra
# karşılaştırması aynı çalıştırmada yapılabilir.
SURUKLENME_DK = [15, 30]
SURUKLENME = [f"gerilim_farki__{a}_{d}dk" for d in SURUKLENME_DK for a in ("egim", "fark")]
SURUKLENME_KAT_BAGIMLI = [f"soc_farki_{d}dk" for d in SURUKLENME_DK]
SURUKLENME_YARDIMCI = [f"{a}_{d}dk" for d in SURUKLENME_DK for a in ("soc_degisim", "akim_Ah")]

# ============================================================================
# VERİYİ OKU
# ============================================================================
split = pd.read_csv(SPLIT, sep=";")
grup = dict(zip(split["dosya"], split["grup"]))
liste = pd.read_csv(os.path.join(ARIZALI, "ariza_listesi.csv"), sep=";")
liste = liste[liste["kullanilabilir"]]                      # görünmeyen arızalar çıkarılır (A seçeneği)
# BİZİM KARARIMIZ (yanlis_alarm_analizi.py bulgusu): batarya sıcaklık sensörü TAKILMASI gözlemlenemez kabul edilir
# ve eğitimden de değerlendirmeden de çıkarılır. Kanıt (ham+fizik+gecmis, 5 kat):
#   (1) sağlam sıcaklık da sık sık 5 dk boyunca hiç değişmiyor (1 °C çözünürlük; sağlam pencerelerin ~%33'ü)
#   (2) RF ve XGBoost bu arızayı yalnızca %5–7 oranında doğru buldu
#   (3) bu sınıf yüzünden sıcaklığı sabit sağlam pencereler 16 kat daha sık "takılma" sanıldı
#       (%14.2 / %0.9; XGBoost yanlış alarmlarının %37'si)
# Görünürlük filtresi (değişen oran ≥ %5) bu dosyaları geçiriyor, çünkü gerçek sıcaklık arada 1 °C değişince
# donmuş değer ondan farklı oluyor; ama aynı durum sağlam veride de olağan (sıcaklık dakikalarca sabit).
GOZLEMLENEMEZ = {("takilma", T_BAT)}
cikan = [(a, s) in GOZLEMLENEMEZ for a, s in zip(liste["ariza_tipi"], liste["ariza_sinyali"])]
print(f"Gözlemlenemez kabul edilip çıkarılan arızalı dosya: {sum(cikan)}  {sorted(GOZLEMLENEMEZ)}\n")
liste = liste[~np.array(cikan)]

saglam = {os.path.basename(f): pd.read_csv(f, sep=";") for f in sorted(glob.glob(os.path.join(TEMIZ, "*.csv")))}
egitim_surusleri = sorted(a for a in saglam if grup.get(a) == "egitim")
test_surusleri = sorted(a for a in saglam if grup.get(a) == "test")

# Sürüş bazında 5 kat: yalnızca eğitim sürüşleri bölünür; test sürüşleri (split.csv) en sona saklanır
rng = np.random.default_rng(SEED)
karisik = list(rng.permutation(egitim_surusleri))
kat = {ad: i % KAT_SAYISI for i, ad in enumerate(karisik)}
kat.update({ad: -1 for ad in test_surusleri})              # -1 = son test

def yeni_sutunlar(d):
    # Satır bazında kalıntılar (formüllerin kaynağı yukarıdaki YENI sözlüğünde)
    return pd.DataFrame({
        "bat_guc": d[V_BAT] * d[I_BAT],
        "gerilim_farki": d[ISI_V] - d[V_BAT],
        "isitici_VI_farki": d[ISI_V] * d[ISI_I] - d[ISI_P],
        "isitici_guc_farki": d[ISTENEN] - d[ISI_P],
        "su_isinmasi": d[CIKIS] - d[GIRIS],
    })


def pencereler(x, baslangiclar):
    # x: (satır, kanal) → (pencere, PENCERE, kanal); kopyasız görünüm
    v = sliding_window_view(x, PENCERE, axis=0)            # (satır−PENCERE+1, kanal, PENCERE)
    return np.transpose(v[baslangiclar], (0, 2, 1))


def egim(W):
    # her kanal için pencere boyunca doğrusal eğim [birim / s] (en küçük kareler)
    t = (np.arange(PENCERE) - (PENCERE - 1) / 2) * DT
    return np.einsum("t,ntc->nc", t, W - W.mean(axis=1, keepdims=True)) / np.sum(t ** 2)


# Pencerede gerilimin akıma göre eğimi (Rint'teki R'nin pencere tahmini). Akım yeterince değişmiyorsa hesaplanmaz.
MIN_AKIM_STD = 10.0      # BİZİM KARARIMIZ: pencerede akım std < 10 A ise eğim güvenilmez → NaN


def vi_egimi(W, i_v, i_i):
    V, I = W[:, :, i_v], W[:, :, i_i]
    Vc, Ic = V - V.mean(1, keepdims=True), I - I.mean(1, keepdims=True)
    e = np.sum(Vc * Ic, 1) / np.maximum(np.sum(Ic ** 2, 1), 1e-9)
    return np.where(I.std(1) >= MIN_AKIM_STD, e, np.nan)


kanallar = HAM + list(YENI)
iv, ii, it = kanallar.index(V_BAT), kanallar.index(I_BAT), kanallar.index(T_BAT)


def pencere_ozellikleri(W):
    # W: (pencere, PENCERE, kanal) tam çözünürlük. Her kanal için istatistikler + pencere kalıntıları
    # İstatistikler Chen vd. 2026'daki zaman alanı özelliklerine benzer (ortalama, std, tepe, çarpıklık, basıklık)
    o = {}
    fark = np.diff(W, axis=1)
    istat = {
        "ort": W.mean(1), "std": W.std(1), "min": W.min(1), "max": W.max(1),
        "egim": egim(W),                                   # sürüklenme
        "son_ilk": W[:, -1] - W[:, 0],
        "degisim_orani": (np.abs(fark) > 1e-9).mean(1),    # takılma → 0
        "ort_mutlak_fark": np.abs(fark).mean(1),           # doğruluk kaybı (gürültü)
    }
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # neredeyse sabit pencerelerde scipy uyarısı
        istat["carpiklik"] = np.nan_to_num(skew(W, axis=1))     # sabit pencerede tanımsız → 0
        istat["basiklik"] = np.nan_to_num(kurtosis(W, axis=1))
    for ad, deger in istat.items():
        for c, kn in enumerate(kanallar):
            o[f"{kn}__{ad}"] = deger[:, c]
    # sabite bağlı kalıntıların yapı taşları (yukarıdaki KAT_BAGIMLI açıklamasına bak)
    soc, akim = W[:, :, kanallar.index(SOC)], W[:, :, ii]
    o["isitici_guc_pozitif__ort"] = np.clip(W[:, :, kanallar.index(ISI_P)], 0, None).mean(1)
    o["soc_degisim"] = soc[:, -1] - soc[:, 0]
    o["akim_Ah"] = akim.sum(1) * DT / 3600
    o["vi_egimi"] = vi_egimi(W, iv, ii)
    return o


def aralik_toplami(v, bas, son):
    # [bas, son] aralıklarının toplamı (kümülatif toplamla, her pencere için)
    c = np.concatenate([[0.0], np.cumsum(v)])
    return c[son + 1] - c[bas]


def gecmis_egimi(y, son, uzunluk):
    # her pencere için son `uzunluk` satırdaki doğrusal eğim [birim/s] (sürüş başında eldeki kadar)
    # en küçük kareler; t pencere sonuna göre (sayısal doğruluk için)
    bas = np.maximum(son - uzunluk + 1, 0)
    egimler = np.empty(len(son))
    for j, (b, s) in enumerate(zip(bas, son)):
        t = (np.arange(b, s + 1) - s) * DT
        tc = t - t.mean()
        egimler[j] = np.dot(tc, y[b:s + 1] - y[b:s + 1].mean()) / np.dot(tc, tc)
    return egimler


def uzun_gecmis(x, son):
    # x: (satır, kanal) bütün dosya; son: pencerelerin bitiş satırları. Açıklama yukarıda (UZUN).
    bas = np.maximum(son - GECMIS + 1, 0)                  # geçmişin ilk satırı (sürüş başında daha kısa)
    say = son - bas + 1

    o = {}
    o["gerilim_farki__egim_5dk"] = gecmis_egimi(x[:, kanallar.index("gerilim_farki")], son, GECMIS)
    # SoC ve akım yapı taşları (30 s'lik soc_degisim / akim_Ah ile aynı tanım, 5 dk için)
    soc = x[:, kanallar.index(SOC)]
    o["soc_degisim_5dk"] = soc[son] - soc[bas]
    o["akim_Ah_5dk"] = aralik_toplami(x[:, ii], bas, son) * DT / 3600
    # değerin son değiştiği satır → o andan beri geçen süre
    n = np.arange(len(x))
    for kn in DEGISMEDEN:
        v = x[:, kanallar.index(kn)]
        degisti = np.r_[True, np.abs(np.diff(v)) > 1e-9]
        son_degisim = np.maximum.accumulate(np.where(degisti, n, 0))
        o[f"{kn}__degismeden_s"] = np.minimum(son - son_degisim[son], say - 1) * DT
    return o


def suruklenme_ozellikleri(x, son):
    # 15 / 30 dk'lık özellikler (açıklama yukarıda, SURUKLENME). Yalnızca geçmiş veri kullanılır.
    y = x[:, kanallar.index("gerilim_farki")]
    soc, akim = x[:, kanallar.index(SOC)], x[:, ii]
    o = {}
    for d in SURUKLENME_DK:
        n = int(round(d * 60 / DT))                        # dakika → satır
        bas = np.maximum(son - n + 1, 0)
        o[f"gerilim_farki__egim_{d}dk"] = gecmis_egimi(y, son, n)
        once = np.maximum(son - n, PENCERE - 1)            # d dk önceki 30 s'nin son satırı (en erken: sürüş başı)
        o[f"gerilim_farki__fark_{d}dk"] = (aralik_toplami(y, son - PENCERE + 1, son)
                                           - aralik_toplami(y, once - PENCERE + 1, once)) / PENCERE
        o[f"soc_degisim_{d}dk"] = soc[son] - soc[bas]
        o[f"akim_Ah_{d}dk"] = aralik_toplami(akim, bas, son) * DT / 3600
    return o


# ============================================================================
# PENCERELERİ OLUŞTUR
# Sağlam pencereler: yalnızca temiz sürüşlerden. Arızalı dosyaların arıza öncesi kısmı temiz sürüşün
# birebir kopyası olduğu için tekrar alınmaz; arızalı dosyalardan yalnızca SONU arıza başladıktan sonra
# olan pencereler alınır (etiket = pencerenin son anındaki durum).
# ============================================================================
oz_parcalar, meta_parcalar, X_ham, X_fizik = [], [], [], []
ham_idx = list(range(len(HAM)))
fizik_idx = list(range(len(HAM), len(kanallar)))


def isle(d, ad, kaynak, tip, sinyal, siddet, n0):
    x = pd.concat([d[HAM], yeni_sutunlar(d)], axis=1).to_numpy(float)
    bas = np.arange(0, len(x) - PENCERE + 1, ADIM)
    if n0 is not None:
        bas = bas[bas + PENCERE - 1 >= n0]
    W = pencereler(x, bas)
    son = bas + PENCERE - 1
    oz_parcalar.append(pd.DataFrame({**pencere_ozellikleri(W), **uzun_gecmis(x, son),
                                     **suruklenme_ozellikleri(x, son)}))
    meta_parcalar.append(pd.DataFrame({
        "dosya": ad, "surus": kaynak, "grup": grup.get(kaynak, "?"), "kat": kat[kaynak],
        "pencere_bitis_s": np.round(son * DT, 1),
        "ariza": 0 if n0 is None else 1,
        "ariza_tipi": "saglam" if n0 is None else tip,
        "ariza_sinyali": "" if n0 is None else sinyal,
        "ariza_siddeti": 0.0 if n0 is None else siddet,
        "ariza_suresi_s": 0.0 if n0 is None else np.round((son - n0 + 1) * DT, 1),   # arıza ne zamandır var
    }))
    Wd = W[:, ::DL_SEYREKLESTIR].astype(np.float32)        # derin öğrenme için 2 Hz
    X_ham.append(Wd[:, :, ham_idx])
    X_fizik.append(Wd[:, :, fizik_idx])


for ad, d in saglam.items():
    isle(d, ad, ad, None, None, None, None)
for _, r in liste.iterrows():
    d = pd.read_csv(os.path.join(ARIZALI, r["dosya"]), sep=";", usecols=HAM + ["ariza"])   # etiket metin sütunları gereksiz
    n0 = int(d["ariza"].to_numpy().argmax())               # arızanın başladığı satır
    isle(d, r["dosya"], r["kaynak"], r["ariza_tipi"], r["ariza_sinyali"], r["ariza_siddeti"], n0)

oz = pd.concat(oz_parcalar, ignore_index=True)
meta = pd.concat(meta_parcalar, ignore_index=True)
X_ham, X_fizik = np.concatenate(X_ham), np.concatenate(X_fizik)

# ============================================================================
# KAYDET
# ============================================================================
os.makedirs(CIKTI, exist_ok=True)
pd.concat([meta, oz], axis=1).to_csv(os.path.join(CIKTI, "pencereler_ozellik.csv"), sep=";", index=False)
if DL_KAYDET:
    np.savez_compressed(os.path.join(CIKTI, "pencereler_ham.npz"), X_ham=X_ham, X_fizik=X_fizik)

haric = YARDIMCI + UZUN + SURUKLENME + SURUKLENME_YARDIMCI     # kendi gruplarında olanlar
ozellik_gruplari = {
    "ham_istatistik": [c for c in oz.columns if c.split("__")[0] in HAM and c not in haric],
    "fizik_dusuk": [c for c in oz.columns if c.split("__")[0] in YENI and c not in haric]
                   + [k for k, v in KAT_BAGIMLI.items() if v == "dusuk"],
    "fizik_riskli": [k for k, v in KAT_BAGIMLI.items() if v == "riskli"],
    "uzun_gecmis": UZUN + UZUN_KAT_BAGIMLI,
    "suruklenme": SURUKLENME + SURUKLENME_KAT_BAGIMLI,
    "yardimci": YARDIMCI + SURUKLENME_YARDIMCI,
}
bilgi = {
    "pencere_satir": PENCERE, "adim_satir": ADIM, "dl_seyreklestir": DL_SEYREKLESTIR,
    "ham_kanallar": HAM, "fizik_kanallar": list(YENI), "ozellik_gruplari": ozellik_gruplari,
    "kat": kat, "kat_bagimli": KAT_BAGIMLI, "min_akim_std": MIN_AKIM_STD, "gecmis_satir": GECMIS,
    "gozlemlenemez": sorted(GOZLEMLENEMEZ),
}
with open(os.path.join(CIKTI, "bilgi.json"), "w", encoding="utf-8") as f:
    json.dump(bilgi, f, ensure_ascii=False, indent=1)

# ============================================================================
# ÖZET
# ============================================================================
pd.set_option("display.width", 200)
print(f"Toplam pencere: {len(meta)}")
print(f"Özellik sayısı — ham istatistik: {len(ozellik_gruplari['ham_istatistik'])}, fizik (düşük risk): "
      f"{len(ozellik_gruplari['fizik_dusuk'])}, fizik (riskli): {len(ozellik_gruplari['fizik_riskli'])}, "
      f"uzun geçmiş: {len(ozellik_gruplari['uzun_gecmis'])}, sürüklenme: {len(ozellik_gruplari['suruklenme'])}"
      f"  (soc_farki, soc_farki_5/15/30dk, su_isinmasi_farki, direnc_orani her katta model kodunda hesaplanır)")
print(f"Derin öğrenme dizileri: X_ham {X_ham.shape}, X_fizik {X_fizik.shape}  (pencere, zaman adımı, kanal)\n")
print("Pencere sayısı, arıza tipi × grup:")
print(pd.crosstab(meta["ariza_tipi"], meta["grup"], margins=True, margins_name="toplam").to_string())
print("\nKatlara göre sürüş ve pencere sayısı (−1 = son test):")
kt = meta.groupby("kat").agg(surus=("surus", "nunique"), pencere=("surus", "size"),
                             arizali_oran=("ariza", "mean")).round(2)
print(kt.to_string())
print(f"\nV–I eğimi hesaplanamayan pencere (akım std < {MIN_AKIM_STD} A): %{100 * oz['vi_egimi'].isna().mean():.0f}")
# Kontrol amaçlı: sabitler eğitim sürüşlerinin sağlam pencerelerinden (model kodunda her katta ayrıca hesaplanır)
from ortak import kat_sabitleri, fizik_ekle
tum = pd.concat([meta, oz], axis=1)
sab = kat_sabitleri(tum, tum["kat"] >= 0, bilgi)
print(f"Kontrol sabitleri (28 eğitim sürüşü): K = {sab['K']:.1f} W/°C, Q = {sab['Q']:.1f} Ah, "
      f"beklenen V–I eğimi = {sab['R_fit'][0]:.4f}·T + {sab['R_fit'][1]:.4f} ohm")
print("\nSağlam pencerelerde kalıntılar (ortanca ve %95 aralığı) — sıfıra/bire yakın olmalı:")
s = fizik_ekle(tum, sab)[meta["ariza"] == 0]
for c in ["gerilim_farki__ort", "isitici_VI_farki__ort", "isitici_guc_farki__ort", "su_isinmasi_farki__ort",
          "soc_farki", "direnc_orani"]:
    q = s[c].quantile([0.025, 0.5, 0.975])
    print(f"  {c:28s} ortanca {q[0.5]:9.3f}   [%2.5: {q[0.025]:9.3f}, %97.5: {q[0.975]:9.3f}]")
# Uzun geçmiş özellikleri işe yarıyor mu? Arıza tipine göre ortanca |değer| — sağlamdan belirgin farklıysa ayırt edici
u = fizik_ekle(tum, sab)
print("\nUzun geçmiş özellikleri, arıza tipine göre ortanca |değer| (sağlam satırıyla karşılaştır):")
print(u.groupby(meta["ariza_tipi"])[ozellik_gruplari["uzun_gecmis"]].agg(lambda v: v.abs().median())
      .rename(columns=lambda c: c.replace("Battery ", "").replace(" [V]", "").replace(" [A]", "")
              .replace(" [°C]", "")).to_string(float_format=lambda v: f"{v:.4g}"))
# Yeni sürüklenme özellikleri sürüklenmeyi sabit kaymadan ayırıyor mu? YALNIZCA eğitim sürüşleri (test'e bakılmaz).
# Beklenti: egim ve fark sürüklenmede sağlamdan ve sabit kaymadan büyük; soc_farki akım arızalarında büyük.
e = u["kat"] >= 0
print("\nSürüklenme özellikleri, arıza tipi × sensöre göre ortanca |değer| (yalnızca eğitim sürüşleri):")
etiket = (meta["ariza_tipi"] + " " + meta["ariza_sinyali"].str.replace("Battery ", "").str.split(" ").str[0]).str.strip()
secili = meta["ariza_tipi"].isin(["saglam", "surukleme", "sabit_kayma", "kazanc"])
print(u[e & secili].groupby(etiket[e & secili])[ozellik_gruplari["suruklenme"]].agg(lambda v: v.abs().median())
      .rename(columns=lambda c: c.replace("gerilim_farki__", "Vfark_")).to_string(float_format=lambda v: f"{v:.3g}"))
if DL_KAYDET:
    kayit_mb = os.path.getsize(os.path.join(CIKTI, "pencereler_ham.npz")) / 1e6
    print(f"\nKaydedildi: {CIKTI}: pencereler_ozellik.csv, pencereler_ham.npz ({kayit_mb:.0f} MB), bilgi.json")
else:
    print(f"\nKaydedildi: {CIKTI}: pencereler_ozellik.csv, bilgi.json (derin öğrenme dizileri kaydedilmedi)")
