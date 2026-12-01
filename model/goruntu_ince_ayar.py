import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

BURASI = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [BURASI, os.path.dirname(BURASI)]
from ortak import ANA_KLASOR, VERI, SEED, veriyi_oku, bolmeler, degerlendir
import goruntu_ozellik as GO          # aynı görüntü dönüşümü (GAF, mozaik) ve aynı ImageNet ağları

# İNCE AYAR (FINE-TUNING) — ImageNet'te eğitilmiş CNN'in son katmanlarını BİZİM verimizle yeniden eğitmek.
#   goruntu_ozellik.py'de ağ hiç değişmiyordu (donuk, yalnızca özellik çıkarıcı). Burada:
#     - ağın başı (genel desenler: kenar, doku) DONUK kalır → az veriyle ezber riski azalır
#     - ağın sonu (ACILANLAR ayarı) ve yeni karar katmanı (10 sınıf) bizim arızalarımıza göre eğitilir
#   Görüntü dönüşümü goruntu_ozellik.py'deki ile BİREBİR aynı (DONUSUM, KANALLAR oradan okunur).
# PROTOKOL ml_modeller.py / goruntu_siniflandir.py ile AYNI: aynı sürüş bazlı katlar, aynı ölçütler (ortak.degerlendir),
#   test sürüşlerine yalnızca SON_TEST'te dokunulur.
# SIZINTI: ağ yalnızca o katın EĞİTİM sürüşleriyle eğitilir. Kaç tur eğitileceği (erken durdurma), eğitim sürüşlerinin
#   içinden ayrılan İÇ DOĞRULAMA sürüşlerine bakılarak seçilir; katın asıl doğrulama sürüşleri hiç kullanılmaz.
# KALDIĞI YERDEN DEVAM: her (bölme, model, açılan) bitince dosyası yazılır; yarıda kalan eğitim her turun sonunda
#   kaydedilir (…_ara.pt) ve tekrar çalışınca o turdan devam eder. Colab'da GPU ŞART (CPU'da çok yavaş).

# ============================================================================
# AYARLAR
# ============================================================================
MODELLER = ["mobilenet_v2", "resnet18", "alexnet", "vgg16"]      # hafiften ağıra
# Hangi katmanlar bizim veriyle eğitilsin ("katmanlarla oynamak"):
#   "kafa"     : yalnızca yeni karar katmanı (ağın geri kalanı donuk)
#   "son_blok" : son evrişim bloğu + sınıflandırıcı (önerilen, yaygın ince ayar biçimi)
#   "hepsi"    : bütün ağ (en esnek, ezber riski en yüksek, en yavaş)
ACILANLAR = ["son_blok"]
EPOK = 10                 # en fazla tur
SABIR = 3                 # iç doğrulamada bu kadar tur iyileşme olmazsa dur (erken durdurma)
PAKET = 64
OGRENME_HIZI = 1e-4       # önceden eğitilmiş ağırlıkları bozmamak için küçük (ince ayarda yaygın)
IC_DOG_ORANI = 0.2        # erken durdurma için eğitim sürüşlerinin %20'si iç doğrulama (sürüş bazında)
MAKS_ORNEK = None         # her turda en fazla bu kadar eğitim penceresi (None = hepsi; hız için ör. 20000)
SON_TEST = False          # YALNIZCA bütün kararlar bittikten sonra, bir kez True
CIHAZ = GO.CIHAZ
RAPOR = os.path.join(ANA_KLASOR, "reports", "model")
TAHMIN = os.path.join(ANA_KLASOR, "data", "model")


# ============================================================================
# AĞ: yeni karar katmanı + hangi katmanlar eğitilecek
# ============================================================================
def ag_kur(ad, sinif_sayisi, acilan):
    ag = GO.ag_yukle(ad).cpu()
    if ad in ("alexnet", "vgg16"):
        ag.classifier[6] = nn.Linear(4096, sinif_sayisi)
        kafa = [ag.classifier[6]]
        son_blok = [ag.features[10 if ad == "alexnet" else 24:], ag.classifier]   # AlexNet conv5 · VGG16 5. blok
    elif ad == "resnet18":
        ag.fc = nn.Linear(512, sinif_sayisi)
        kafa, son_blok = [ag.fc], [ag.layer4, ag.fc]
    elif ad == "mobilenet_v2":
        ag.classifier[1] = nn.Linear(1280, sinif_sayisi)
        kafa, son_blok = [ag.classifier[1]], [ag.features[14:], ag.classifier]
    else:
        raise ValueError(ad)
    egitilecek = {"kafa": kafa, "son_blok": son_blok, "hepsi": [ag]}[acilan]
    for p in ag.parameters():
        p.requires_grad = False
    for m in egitilecek:
        for p in m.parameters():
            p.requires_grad = True
    return ag.to(CIHAZ)


def egitim_moduna_al(ag):
    # Donuk kısımdaki BatchNorm katmanları ImageNet istatistiklerini korusun (yalnızca eğitilen kısım öğrenir)
    ag.train()
    for m in ag.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def tahmin_et(ag, dizi, satirlar):
    ag.eval()
    cikti = []
    with torch.no_grad(), torch.autocast(CIHAZ.type, enabled=CIHAZ.type == "cuda"):
        for i in range(0, len(satirlar), PAKET * 2):
            x = GO.goruntu(dizi[satirlar[i:i + PAKET * 2]]).to(CIHAZ)
            cikti.append(ag(x).argmax(1).cpu().numpy())
    return np.concatenate(cikti) if cikti else np.array([], int)


def egit(ad, acilan, dizi, i_ogr, y_ogr, i_dog, y_dog, sinif_sayisi, ara_yol, tohum):
    torch.manual_seed(tohum)
    rng = np.random.default_rng(tohum)
    ag = ag_kur(ad, sinif_sayisi, acilan)
    opt = torch.optim.Adam([p for p in ag.parameters() if p.requires_grad], lr=OGRENME_HIZI)
    # sınıf dengesizliği: az görülen arıza tiplerinin hatası daha çok cezalandırılır (ML'deki "balanced" ile aynı mantık)
    agirlik = np.ones(sinif_sayisi, np.float32)
    mevcut = np.unique(y_ogr)
    agirlik[mevcut] = compute_class_weight("balanced", classes=mevcut, y=y_ogr)
    kayip_f = nn.CrossEntropyLoss(weight=torch.tensor(agirlik, device=CIHAZ))
    olcekleyici = torch.amp.GradScaler(CIHAZ.type, enabled=CIHAZ.type == "cuda")
    bas, en_iyi_f1, en_iyi_durum, bekleme = 0, -1.0, None, 0
    if os.path.exists(ara_yol):                                   # yarıda kalan eğitimden devam
        k = torch.load(ara_yol, map_location=CIHAZ, weights_only=False)
        ag.load_state_dict(k["ag"])
        opt.load_state_dict(k["opt"])
        bas, en_iyi_f1, en_iyi_durum, bekleme = k["epok"] + 1, k["en_iyi_f1"], k["en_iyi_durum"], k["bekleme"]
        rng = np.random.default_rng(tohum + bas)
        print(f"      (yarıda kalan eğitimden devam: {bas + 1}. turdan)")
    for epok in range(bas, EPOK):
        if bekleme >= SABIR:
            break
        t0 = time.time()
        egitim_moduna_al(ag)
        sira = rng.permutation(len(i_ogr))
        if MAKS_ORNEK:
            sira = sira[:MAKS_ORNEK]
        toplam = 0.0
        for j in range(0, len(sira), PAKET):
            s = sira[j:j + PAKET]
            x = GO.goruntu(dizi[i_ogr[s]]).to(CIHAZ)
            y = torch.as_tensor(y_ogr[s], device=CIHAZ)
            opt.zero_grad()
            with torch.autocast(CIHAZ.type, enabled=CIHAZ.type == "cuda"):
                kayip = kayip_f(ag(x), y)
            olcekleyici.scale(kayip).backward()
            olcekleyici.step(opt)
            olcekleyici.update()
            toplam += kayip.item() * len(s)
        f1 = f1_score(y_dog, tahmin_et(ag, dizi, i_dog), labels=np.arange(sinif_sayisi), average="macro",
                      zero_division=0)
        if f1 > en_iyi_f1:
            en_iyi_f1, bekleme = f1, 0
            en_iyi_durum = {k: v.detach().cpu().clone() for k, v in ag.state_dict().items()}
        else:
            bekleme += 1
        print(f"      tur {epok + 1:2d}: kayıp {toplam / len(sira):.3f}  iç doğrulama macro-F1 {f1:.3f}"
              f"{'  ← en iyi' if bekleme == 0 else ''}  ({time.time() - t0:.0f} s)", flush=True)
        torch.save({"ag": ag.state_dict(), "opt": opt.state_dict(), "epok": epok, "en_iyi_f1": en_iyi_f1,
                    "en_iyi_durum": en_iyi_durum, "bekleme": bekleme}, ara_yol + ".tmp")
        os.replace(ara_yol + ".tmp", ara_yol)
    ag.load_state_dict(en_iyi_durum)                              # iç doğrulamada en iyi turun ağırlıkları
    return ag, en_iyi_f1


def atomik_csv(df, yol):
    df.to_csv(yol + ".tmp", sep=";", index=False)
    os.replace(yol + ".tmp", yol)


# ============================================================================
if __name__ == "__main__":
    oz, bilgi = veriyi_oku()
    cv, son = bolmeler(oz)
    adim_s = bilgi["adim_satir"] * 0.1
    siniflar = np.array(sorted(oz["ariza_tipi"].unique()))
    y_hepsi = np.searchsorted(siniflar, oz["ariza_tipi"].to_numpy())
    d = np.load(os.path.join(VERI, "pencereler_ham.npz"))
    dizi = d["X_ham"] if GO.KANALLAR == "ham" else np.concatenate([d["X_ham"], d["X_fizik"]], axis=2)
    assert len(dizi) == len(oz), "pencereler_ham.npz ile pencereler_ozellik.csv uyuşmuyor"
    dizi = np.nan_to_num(dizi.astype(np.float32))
    ek = "_son_test" if SON_TEST else ""
    PARCA = os.path.join(TAHMIN, f"ince_ayar_parcalar{ek}")
    os.makedirs(PARCA, exist_ok=True)
    os.makedirs(RAPOR, exist_ok=True)
    bolme_listesi = ([("son_test", son[0], son[1])] if SON_TEST
                     else [(f"kat{i}", tr, va) for i, (tr, va) in enumerate(cv)])
    if SON_TEST:
        print("!!! SON TEST: 28 eğitim sürüşüyle eğitilip 7 test sürüşünde ölçülüyor !!!\n")
    print(f"Pencere: {len(dizi)}  kanal: {dizi.shape[2]}  dönüşüm: {GO.DONUSUM}  cihaz: {CIHAZ}\n")
    meta_kolon = ["dosya", "ariza_tipi", "ariza_siddeti", "ariza_suresi_s", "pencere_bitis_s"]

    for b_no, (bolme, egitim, dogrulama) in enumerate(bolme_listesi):
        i_tr, i_va = np.flatnonzero(egitim.to_numpy()), np.flatnonzero(dogrulama.to_numpy())
        # iç doğrulama: eğitim sürüşlerinin bir kısmı (sürüş bazında) — yalnızca erken durdurma için
        rng = np.random.default_rng(SEED + b_no)
        suruslar = np.unique(oz["surus"].to_numpy()[i_tr])
        ic = rng.choice(suruslar, size=max(1, round(len(suruslar) * IC_DOG_ORANI)), replace=False)
        ic_mi = np.isin(oz["surus"].to_numpy()[i_tr], ic)
        i_ogr, i_dog = i_tr[~ic_mi], i_tr[ic_mi]
        meta_va = oz.loc[i_va, meta_kolon].reset_index(drop=True)
        y_va = siniflar[y_hepsi[i_va]]
        print(f"=== {bolme}: eğitim {len(i_ogr)} + iç doğrulama {len(i_dog)} pencere, "
              f"doğrulama {len(i_va)} pencere ===", flush=True)
        for ad in MODELLER:
            for acilan in ACILANLAR:
                yol = os.path.join(PARCA, f"{bolme}__{ad}__{acilan}")
                if os.path.exists(yol + "_sonuc.csv"):
                    print(f"  {ad:13s} {acilan:9s} zaten var → atlandı")
                    continue
                print(f"  {ad:13s} {acilan:9s} eğitiliyor…", flush=True)
                t0 = time.time()
                ag, ic_f1 = egit(ad, acilan, dizi, i_ogr, y_hepsi[i_ogr], i_dog, y_hepsi[i_dog], len(siniflar),
                                 yol + "_ara.pt", SEED + b_no)
                egitim_s = time.time() - t0
                t0 = time.time()
                tahmin = siniflar[tahmin_et(ag, dizi, i_va)]
                tahmin_ms = (time.time() - t0) / len(i_va) * 1000
                r = {"bolme": bolme, "model": f"{ad}_{acilan}", "ozellik_seti": "ince_ayar",
                     "egitilen_parametre_milyon": sum(p.numel() for p in ag.parameters() if p.requires_grad) / 1e6,
                     "ic_dogrulama_macro_f1": ic_f1,
                     "macro_f1": f1_score(y_va, tahmin, labels=siniflar, average="macro", zero_division=0),
                     **degerlendir(meta_va, y_va, tahmin, adim_s), "egitim_s": egitim_s,
                     "tahmin_ms_pencere": tahmin_ms}
                atomik_csv(meta_va.assign(bolme=bolme, model=r["model"], ozellik_seti="ince_ayar", tahmin=tahmin),
                           yol + "_tahmin.csv")
                atomik_csv(pd.DataFrame([r]), yol + "_sonuc.csv")
                if os.path.exists(yol + "_ara.pt"):
                    os.remove(yol + "_ara.pt")                    # bitti → ara kayıt gereksiz
                print(f"      → macro-F1 {r['macro_f1']:.3f}  tespit-F1 {r['tespit_f1']:.3f}  "
                      f"yanlış alarm/saat {r['yanlis_alarm_saatte']:.1f}  ({egitim_s / 60:.1f} dk)", flush=True)
                del ag
                if CIHAZ.type == "cuda":
                    torch.cuda.empty_cache()
        print()

    beklenen = [os.path.join(PARCA, f"{b}__{a}__{c}") for b, _, _ in bolme_listesi for a in MODELLER for c in ACILANLAR]
    eksik = [y for y in beklenen if not os.path.exists(y + "_sonuc.csv")]
    if eksik:
        sys.exit(f"{len(eksik)} parça eksik — kodu tekrar çalıştır, kaldığı yerden devam eder.")
    s = pd.concat([pd.read_csv(y + "_sonuc.csv", sep=";") for y in beklenen], ignore_index=True)
    t = pd.concat([pd.read_csv(y + "_tahmin.csv", sep=";") for y in beklenen], ignore_index=True)
    s.to_csv(os.path.join(RAPOR, f"ince_ayar_sonuclar{ek}.csv"), sep=";", index=False)
    t.to_csv(os.path.join(TAHMIN, f"ince_ayar_tahminler{ek}.csv"), sep=";", index=False)
    olcutler = ["macro_f1", "tespit_f1", "yanlis_alarm_saatte", "tespit_edilen_dosya_orani",
                "tespit_gecikmesi_ortanca_s", "egitilen_parametre_milyon", "egitim_s", "tahmin_ms_pencere"]
    ozet = s.groupby("model")[olcutler].mean()
    ozet.round(3).to_csv(os.path.join(RAPOR, f"ince_ayar_ozet{ek}.csv"), sep=";")
    pd.set_option("display.width", 250)
    print("=== ÖZET (katların ortalaması) ===")
    print(ozet.round(3).to_string())
    print(f"\nKaydedildi: reports/model/ince_ayar_sonuclar{ek}.csv, ince_ayar_ozet{ek}.csv, "
          f"data/model/ince_ayar_tahminler{ek}.csv")
