import json
import os
import shutil
import sys
import time
import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BURASI = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [BURASI, os.path.dirname(BURASI)]
from ortak import (ANA_KLASOR, VERI, SEED, SVM_MAKS_ORNEK, EN_IYI_PARAMETRELER, veriyi_oku, bolmeler,
                   kat_sabitleri, fizik_ekle, ozellik_listesi, model_kur, denetimli_egit_tahmin, degerlendir,
                   en_iyi_parametreleri_oku)

# GÖRÜNTÜ TABANLI ÖZELLİKLER + DOĞADAN ESİNLENEN ÖZELLİK SEÇİMİ — danışmanın PdM-IT çalışmasının
# [İleri, Altun, Narin 2026] bu veriye uygulanması ve fizik bilgili özelliklerle karşılaştırılması.
#   Girdi: goruntu_ozellik.py'nin çıkardığı CNN özellikleri (data/model/cnn_ozellik/) + mevcut 186 özellik
#   Özellik seçimi: ACO (karınca kolonisi), PSO (parçacık sürüsü), GWO (gri kurt) — ikili (seç / seçme) sürümler
#   Sınıflandırıcılar: makaledeki gibi SVM, k-NN, Naive Bayes, Karar Ağacı + karşılaştırma için XGBoost
# PROTOKOL ml_modeller.py ile AYNI: aynı sürüş bazlı katlar, sabitler/normalizasyon/özellik seçimi YALNIZCA her
#   katın eğitim sürüşlerinden, aynı ölçütler (ortak.degerlendir), test sürüşlerine yalnızca SON_TEST'te dokunulur.
# SIZINTI (önemli): özellik seçimi modelin başarısına bakarak çalışır. Seçim bütün veriyle yapılsaydı doğrulama/
#   test bilgisi seçime karışırdı. Burada seçim, her katın EĞİTİM sürüşleri içinde ayrılan iç doğrulama
#   sürüşleriyle yapılır; katın asıl doğrulama sürüşleri seçimde hiç kullanılmaz.
# KALDIĞI YERDEN DEVAM: her (bölme, deney, sınıflandırıcı) bitince ayrı dosyaya yazılır; tekrar çalışınca atlanır.

# ============================================================================
# AYARLAR
# ============================================================================
CNN_KLASOR = os.path.join(VERI, "cnn_ozellik")
MODELLER = ["alexnet", "vgg16", "resnet18", "mobilenet_v2"]
FIZIK = ["ham_istatistik", "fizik_dusuk", "uzun_gecmis"]          # ML ana seti (186 özellik)
# Özellik setleri: "cnn:<model>_<katman>" = o CNN'in özellikleri, "fizik" = ana set
SETLER = {**{f"cnn_{m}_{k}": [f"cnn:{m}_{k}"] for m in MODELLER for k in ("orta", "son")},
          "cnn_birlesik": [f"cnn:{m}_son" for m in MODELLER],                  # makaledeki gibi bütün CNN'ler
          "fizik": ["fizik"],
          "hibrit": [f"cnn:{m}_son" for m in MODELLER] + ["fizik"]}            # CNN + fizik birlikte
# Deneyler: (set, seçim). "yok" = seçim yapılmaz.
DENEYLER = ([(f"cnn_{m}_{k}", "yok") for m in MODELLER for k in ("orta", "son")]      # 1) model + katman
            + [("cnn_birlesik", s) for s in ("yok", "ACO", "PSO", "GWO")]            # 2) makaledeki düzen
            + [("fizik", s) for s in ("yok", "ACO", "PSO", "GWO")]                   # 3) fizik özelliklerine seçim
            + [("hibrit", s) for s in ("yok", "ACO", "PSO", "GWO")])                 # 4) hibrit
SINIFLANDIRICILAR = ["SVM", "kNN", "NB", "DT", "XGBoost"]
# BİZİM KARARLARIMIZ (hesap süresi için):
ON_FILTRE = 1000        # özellik sayısı bundan fazlaysa önce ANOVA-F ile en iyi 1000 (yalnızca eğitimden)
POP, TUR = 20, 30       # meta-sezgisel: popülasyon ve tur sayısı
ALFA = 0.99             # uygunluk = ALFA·macro-F1 + (1−ALFA)·(1 − seçilen oran) [Emary vd. 2016'daki yaygın biçim]
IC_DOG_ORANI = 0.2      # seçim için eğitim sürüşlerinin %20'si iç doğrulama (sürüş bazında)
IC_EGITIM_MAKS, IC_DOG_MAKS = 3000, 2000   # uygunluk hesabında alt örnek (hız)
SON_TEST = False        # YALNIZCA bütün kararlar bittikten sonra, bir kez True
# SVM ve XGBoost: ml_modeller.py ile aynı ayarlar (hiperparametre_en_iyi.json varsa onu kullanır)
AYARLI = True

RAPOR = os.path.join(ANA_KLASOR, "reports", "model")
TAHMIN = os.path.join(ANA_KLASOR, "data", "model")
PARAMETRELER = en_iyi_parametreleri_oku() if AYARLI and os.path.exists(EN_IYI_PARAMETRELER) else {}
GPU_VAR = shutil.which("nvidia-smi") is not None and os.system("nvidia-smi > /dev/null 2>&1") == 0   # Colab GPU


# ============================================================================
# ÖZELLİK MATRİSİ
# ============================================================================
_cnn_onbellek = {}


def cnn_oku(ad):
    if ad not in _cnn_onbellek:
        _cnn_onbellek[ad] = np.load(os.path.join(CNN_KLASOR, f"{ad}.npy"), mmap_mode="r")
    return _cnn_onbellek[ad]


def matris(o, bilgi, set_adi, satir):
    parcalar, adlar = [], []
    for p in SETLER[set_adi]:
        if p == "fizik":
            kol = ozellik_listesi(bilgi, FIZIK)
            parcalar.append(o.loc[satir, kol].to_numpy(np.float32))
            adlar += kol
        else:
            a = cnn_oku(p[4:])
            parcalar.append(np.asarray(a[np.flatnonzero(satir)], dtype=np.float32))
            adlar += [f"{p[4:]}__{i}" for i in range(a.shape[1])]
    return np.concatenate(parcalar, axis=1), np.array(adlar)


def alt_ornek(y, n, rng):
    # sınıf oranlarını koruyarak en fazla n örnek (her sınıftan en az 1)
    if len(y) <= n:
        return np.arange(len(y))
    secilen = []
    for c in np.unique(y):
        i = np.flatnonzero(y == c)
        secilen.append(rng.choice(i, size=max(1, round(n * len(i) / len(y))), replace=False))
    return np.sort(np.concatenate(secilen))


# ============================================================================
# DOĞADAN ESİNLENEN ÖZELLİK SEÇİMİ (ikili: 1 = özellik seçildi)
# ============================================================================
class Uygunluk:
    # Bir özellik alt kümesinin ne kadar iyi olduğu: iç doğrulamada k-NN (k=5) macro-F1, az özellik hafifçe ödüllendirilir
    def __init__(self, X_ogr, y_ogr, X_dog, y_dog, siniflar):
        self.X_ogr, self.y_ogr, self.X_dog, self.y_dog, self.siniflar = X_ogr, y_ogr, X_dog, y_dog, siniflar
        self.D, self.onbellek, self.sayac = X_ogr.shape[1], {}, 0

    def __call__(self, maske):
        k = maske.tobytes()
        if k not in self.onbellek:
            if maske.sum() == 0:
                self.onbellek[k] = 0.0
            else:
                m = KNeighborsClassifier(5).fit(self.X_ogr[:, maske], self.y_ogr)
                f1 = f1_score(self.y_dog, m.predict(self.X_dog[:, maske]), labels=self.siniflar,
                              average="macro", zero_division=0)
                self.onbellek[k] = ALFA * f1 + (1 - ALFA) * (1 - maske.sum() / self.D)
            self.sayac += 1
        return self.onbellek[k]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def pso(f, D, rng):
    # İkili PSO [Kennedy & Eberhart 1997]: hız sürekli, konum = sigmoid(hız) olasılığıyla 1
    w, c1, c2, vmax = 0.7, 1.5, 1.5, 6.0
    x = rng.random((POP, D)) < 0.5
    v = rng.uniform(-1, 1, (POP, D))
    p, pf = x.copy(), np.array([f(a) for a in x])
    g = p[pf.argmax()].copy()
    for _ in range(TUR):
        r1, r2 = rng.random((POP, D)), rng.random((POP, D))
        v = np.clip(w * v + c1 * r1 * (p.astype(float) - x) + c2 * r2 * (g.astype(float) - x), -vmax, vmax)
        x = rng.random((POP, D)) < sigmoid(v)
        xf = np.array([f(a) for a in x])
        iyi = xf > pf
        p[iyi], pf[iyi] = x[iyi], xf[iyi]
        g = p[pf.argmax()].copy()
    return g


def gwo(f, D, rng):
    # İkili GWO [Mirjalili vd. 2014; ikili sürüm Emary vd. 2016]: kurtlar alfa, beta, delta liderlerine göre
    # sürekli konum günceller; özellik, sigmoid(10·(konum − 0.5)) olasılığıyla seçilir
    X = rng.random((POP, D))
    ikili = lambda A: rng.random(A.shape) < sigmoid(10 * (A - 0.5))
    B = ikili(X)
    fit = np.array([f(b) for b in B])
    for t in range(TUR):
        sira = np.argsort(-fit)
        liderler = X[sira[:3]]
        a = 2 - 2 * t / TUR
        yeni = np.zeros_like(X)
        for L in liderler:
            A = 2 * a * rng.random((POP, D)) - a
            C = 2 * rng.random((POP, D))
            yeni += L - A * np.abs(C * L - X)
        X = np.clip(yeni / 3, 0, 1)
        B_yeni = ikili(X)
        fit_yeni = np.array([f(b) for b in B_yeni])
        iyi = fit_yeni > fit
        B[iyi], fit[iyi] = B_yeni[iyi], fit_yeni[iyi]
    return B[fit.argmax()]


def aco(f, D, rng, eta):
    # ACO ile özellik seçimi [Dorigo & Stützle 2004; özellik seçimine uyarlaması yaygın]: her karınca, feromon (τ)
    # ve sezgisel bilgiye (η: ANOVA-F, yalnızca iç eğitimden) göre olasılıkla bir alt küme seçer; en iyi
    # karıncaların özelliklerine feromon eklenir, hepsi buharlaşır.
    alfa, beta, rho = 1.0, 1.0, 0.2
    tau = np.ones(D)
    eta = (eta - eta.min()) / (eta.max() - eta.min() + 1e-12) + 1e-3
    en_iyi, en_iyi_f = None, -1.0
    for _ in range(TUR + 1):
        q = tau ** alfa * eta ** beta
        olas = q / q.sum()
        karincalar, fs = [], []
        for _ in range(POP):
            k = int(rng.integers(max(1, D // 20), max(2, D // 2) + 1))          # alt küme boyu: %5–%50
            m = np.zeros(D, bool)
            m[rng.choice(D, size=k, replace=False, p=olas)] = True
            karincalar.append(m)
            fs.append(f(m))
        fs = np.array(fs)
        if fs.max() > en_iyi_f:
            en_iyi, en_iyi_f = karincalar[fs.argmax()].copy(), fs.max()
        tau *= 1 - rho
        for i in np.argsort(-fs)[:max(1, POP // 5)]:                            # en iyi %20 karınca
            tau[karincalar[i]] += fs[i]
        tau[en_iyi] += en_iyi_f                                                 # şimdiye kadarki en iyi
    return en_iyi


def ozellik_sec(yontem, X_tr, y_tr, surus_tr, siniflar, tohum):
    # Yalnızca EĞİTİM pencereleri: iç eğitim / iç doğrulama sürüş bazında ayrılır
    rng = np.random.default_rng(tohum)
    suruslar = np.unique(surus_tr)
    ic = rng.choice(suruslar, size=max(1, round(len(suruslar) * IC_DOG_ORANI)), replace=False)
    dog = np.isin(surus_tr, ic)
    i_ogr = np.flatnonzero(~dog)[alt_ornek(y_tr[~dog], IC_EGITIM_MAKS, rng)]
    i_dog = np.flatnonzero(dog)[alt_ornek(y_tr[dog], IC_DOG_MAKS, rng)]
    skaler = StandardScaler().fit(X_tr[i_ogr])
    f = Uygunluk(skaler.transform(X_tr[i_ogr]), y_tr[i_ogr], skaler.transform(X_tr[i_dog]), y_tr[i_dog], siniflar)
    D = X_tr.shape[1]
    if yontem == "PSO":
        m = pso(f, D, rng)
    elif yontem == "GWO":
        m = gwo(f, D, rng)
    else:
        eta = np.nan_to_num(f_classif(f.X_ogr, f.y_ogr)[0])
        m = aco(f, D, rng, eta)
    return m, f(m), f.sayac


# ============================================================================
# SINIFLANDIRICILAR
# ============================================================================
def siniflandir(ad, X_tr, y_tr, X_va, rng):
    if ad in ("SVM", "XGBoost"):                       # ML ile aynı model ve kurallar (ortak.py)
        p = dict(PARAMETRELER.get(ad) or {})
        if ad == "XGBoost" and GPU_VAR:
            p["device"] = "cuda"                       # aynı algoritma (hist), yalnızca GPU'da → çok daha hızlı
        return denetimli_egit_tahmin(ad, model_kur(ad, p), X_tr, y_tr, X_va)
    if ad == "kNN":
        m = make_pipeline(StandardScaler(), KNeighborsClassifier(5))
        i = alt_ornek(y_tr, SVM_MAKS_ORNEK, rng)       # k-NN tahmin süresi eğitim boyuyla büyür → SVM ile aynı sınır
        X_tr, y_tr = X_tr[i], y_tr[i]
    elif ad == "NB":
        m = make_pipeline(StandardScaler(), GaussianNB())
    elif ad == "DT":
        m = DecisionTreeClassifier(class_weight="balanced", random_state=SEED)
    else:
        raise ValueError(ad)
    t0 = time.time()
    m.fit(X_tr, y_tr)
    egitim_s = time.time() - t0
    t0 = time.time()
    tahmin = m.predict(X_va)
    return tahmin, egitim_s, (time.time() - t0) / len(X_va) * 1000


def atomik_csv(df, yol):
    df.to_csv(yol + ".tmp", sep=";", index=False)
    os.replace(yol + ".tmp", yol)


# ============================================================================
if __name__ == "__main__":
    oz, bilgi = veriyi_oku()
    cv, son = bolmeler(oz)
    adim_s = bilgi["adim_satir"] * 0.1
    siniflar = sorted(oz["ariza_tipi"].unique())
    ek = "_son_test" if SON_TEST else ""
    PARCA = os.path.join(TAHMIN, f"goruntu_parcalar{ek}")
    os.makedirs(PARCA, exist_ok=True)
    os.makedirs(RAPOR, exist_ok=True)
    bolme_listesi = ([("son_test", son[0], son[1])] if SON_TEST
                     else [(f"kat{i}", tr, va) for i, (tr, va) in enumerate(cv)])
    if SON_TEST:
        print("!!! SON TEST: 28 eğitim sürüşüyle eğitilip 7 test sürüşünde ölçülüyor !!!\n")
    meta_kolon = ["dosya", "ariza_tipi", "ariza_siddeti", "ariza_suresi_s", "pencere_bitis_s"]
    print(f"SVM/XGBoost ayarları: {'AYARLI (hiperparametre_en_iyi.json)' if PARAMETRELER else 'varsayılan'}  |  "
          f"XGBoost: {'GPU' if GPU_VAR else 'CPU'}\n")

    for b_no, (bolme, egitim, dogrulama) in enumerate(bolme_listesi):
        o = fizik_ekle(oz, kat_sabitleri(oz, egitim, bilgi))            # sabitler yalnızca eğitimden
        egitim, dogrulama = egitim.to_numpy(), dogrulama.to_numpy()
        y_tr, y_va = o.loc[egitim, "ariza_tipi"].to_numpy(), o.loc[dogrulama, "ariza_tipi"].to_numpy()
        surus_tr = o.loc[egitim, "surus"].to_numpy()
        meta_va = o.loc[dogrulama, meta_kolon].reset_index(drop=True)
        print(f"=== {bolme}: eğitim {egitim.sum()} pencere, doğrulama {dogrulama.sum()} pencere ===", flush=True)
        hazir = {}
        for set_adi, secim in DENEYLER:
            deney = f"{set_adi}|{secim}"
            dosya_adi = lambda s: os.path.join(PARCA, f"{bolme}__{set_adi}__{secim}__{s}")
            if all(os.path.exists(dosya_adi(s) + "_sonuc.csv") for s in SINIFLANDIRICILAR):
                print(f"  {deney:28s} zaten var → atlandı")
                continue
            if set_adi not in hazir:
                X_tr, adlar = matris(o, bilgi, set_adi, egitim)
                X_va, _ = matris(o, bilgi, set_adi, dogrulama)
                imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(X_tr)  # boşlar eğitim ortancası
                X_tr, X_va = imp.transform(X_tr), imp.transform(X_va)
                if X_tr.shape[1] > ON_FILTRE:                     # ön filtre: yalnızca eğitimden
                    F_, _ = f_classif(X_tr, y_tr)
                    sec = np.sort(np.argsort(-np.nan_to_num(F_))[:ON_FILTRE])
                    X_tr, X_va, adlar = X_tr[:, sec], X_va[:, sec], adlar[sec]
                hazir = {set_adi: (X_tr, X_va, adlar)}              # bellekte yalnızca bir set
            X_tr, X_va, adlar = hazir[set_adi]
            maske_yol = os.path.join(PARCA, f"{bolme}__{set_adi}__{secim}__maske.json")
            if secim == "yok":
                maske, uyg, n_deg, secim_s = np.ones(X_tr.shape[1], bool), np.nan, 0, 0.0
            elif os.path.exists(maske_yol):
                with open(maske_yol, encoding="utf-8") as fh:
                    k = json.load(fh)
                maske = np.isin(adlar, k["secilen"])
                uyg, n_deg, secim_s = k["uygunluk"], k["degerlendirme"], k["sure_s"]
            else:
                t0 = time.time()
                maske, uyg, n_deg = ozellik_sec(secim, X_tr, y_tr, surus_tr, siniflar, SEED + b_no)
                secim_s = time.time() - t0
                with open(maske_yol, "w", encoding="utf-8") as fh:
                    json.dump({"secilen": adlar[maske].tolist(), "uygunluk": uyg, "degerlendirme": n_deg,
                               "sure_s": secim_s}, fh)
            print(f"  {deney:28s} {maske.sum():5d}/{len(maske)} özellik"
                  + (f"  (seçim {secim_s:.0f} s, {n_deg} değerlendirme)" if secim != "yok" else ""), flush=True)
            for ad in SINIFLANDIRICILAR:
                yol = dosya_adi(ad)
                if os.path.exists(yol + "_sonuc.csv"):
                    continue
                rng = np.random.default_rng(SEED + b_no)
                tahmin, egitim_s, tahmin_ms = siniflandir(ad, X_tr[:, maske], y_tr, X_va[:, maske], rng)
                r = {"bolme": bolme, "model": ad, "ozellik_seti": deney, "ozellik_sayisi": int(maske.sum()),
                     "macro_f1": f1_score(y_va, tahmin, labels=siniflar, average="macro", zero_division=0),
                     **degerlendir(meta_va, y_va, tahmin, adim_s), "egitim_s": egitim_s,
                     "tahmin_ms_pencere": tahmin_ms, "secim_s": secim_s}
                atomik_csv(meta_va.assign(bolme=bolme, model=ad, ozellik_seti=deney, tahmin=tahmin), yol + "_tahmin.csv")
                atomik_csv(pd.DataFrame([r]), yol + "_sonuc.csv")
                print(f"      {ad:8s} macro-F1 {r['macro_f1']:.3f}  tespit-F1 {r['tespit_f1']:.3f}  "
                      f"yanlış alarm/saat {r['yanlis_alarm_saatte']:6.1f}", flush=True)
        print()

    beklenen = [os.path.join(PARCA, f"{b}__{s}__{c}__{a}") for b, _, _ in bolme_listesi
                for s, c in DENEYLER for a in SINIFLANDIRICILAR]
    eksik = [y for y in beklenen if not os.path.exists(y + "_sonuc.csv")]
    if eksik:
        sys.exit(f"{len(eksik)} parça eksik — kodu tekrar çalıştır, kaldığı yerden devam eder.")
    s = pd.concat([pd.read_csv(y + "_sonuc.csv", sep=";") for y in beklenen], ignore_index=True)
    t = pd.concat([pd.read_csv(y + "_tahmin.csv", sep=";") for y in beklenen], ignore_index=True)
    s.to_csv(os.path.join(RAPOR, f"goruntu_sonuclar{ek}.csv"), sep=";", index=False)
    t.to_csv(os.path.join(TAHMIN, f"goruntu_tahminler{ek}.csv"), sep=";", index=False)
    olcutler = ["macro_f1", "tespit_f1", "yanlis_alarm_saatte", "tespit_edilen_dosya_orani",
                "tespit_gecikmesi_ortanca_s", "ozellik_sayisi", "tahmin_ms_pencere"]
    ozet = s.groupby(["ozellik_seti", "model"])[olcutler].mean()
    ozet.round(3).to_csv(os.path.join(RAPOR, f"goruntu_ozet{ek}.csv"), sep=";")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print("=== ÖZET (katların ortalaması) ===")
    print(ozet.round(3).to_string())
    print("\n=== macro-F1: deney × sınıflandırıcı ===")
    print(s.pivot_table(index="ozellik_seti", columns="model", values="macro_f1").round(3).to_string())
    print(f"\nKaydedildi: reports/model/goruntu_sonuclar{ek}.csv, goruntu_ozet{ek}.csv, "
          f"data/model/goruntu_tahminler{ek}.csv")
