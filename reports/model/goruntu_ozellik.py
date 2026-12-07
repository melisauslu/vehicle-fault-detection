import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.models as tvm

BURASI = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [BURASI, os.path.dirname(BURASI)]
from ortak import ANA_KLASOR, VERI, SEED

# GÖRÜNTÜ TABANLI ÖZELLİK ÇIKARMA — danışmanın PdM-IT çalışmasının [İleri, Altun, Narin 2026] bu veriye uygulanması
#   1) her 30 s'lik pencere (2 Hz, 60 adım) → 2B görüntü
#   2) görüntü → ImageNet'te önceden eğitilmiş CNN (AlexNet, VGG16, ResNet18, MobileNetV2) → özellik vektörü
#   3) özellikler data/model/cnn_ozellik/<model>_<katman>.npy olarak kaydedilir (satır sırası pencereler_ozellik.csv ile aynı)
# Sınıflandırma ve özellik seçimi (ACO / PSO / GWO) ayrı betikte: goruntu_siniflandir.py
#
# SIZINTI: CNN'ler bu veriyi hiç görmedi (ağırlıklar donuk, ImageNet) ve dönüşüm her pencereye tek başına uygulanır
#   (yalnızca o pencerenin değerleri kullanılır) → bu adımda eğitim/test bilgisi karışmaz.
# KALDIĞI YERDEN DEVAM: her (model, katman) bitince dosyası yazılır; kod tekrar çalışınca biten dosyalar atlanır.
# Colab'da GPU ile çalıştırılması önerilir (CPU'da da çalışır, yavaş).

# ============================================================================
# AYARLAR
# ============================================================================
# Görüntü dönüşümü. "gaf" = Gramian Açısal Toplam Alanı (GASF) — zaman serisini görüntüye çevirmede yaygın bir yöntem.
#   BİZİM KARARIMIZ (YER TUTUCU): PdM-IT dönüşümünün ayrıntıları makalenin tam metninden alınınca
#   pdm_it() fonksiyonu doldurulup DONUSUM = "pdm_it" yapılacak. Geri kalan her şey aynı kalır.
DONUSUM = "gaf"
KANALLAR = "ham+fizik"          # "ham" (13 sinyal) ya da "ham+fizik" (13 sinyal + 5 fizik kanalı = 18)
MODELLER = ["alexnet", "vgg16", "resnet18", "mobilenet_v2"]
# "Katmanlarla oynamak": aynı ağın farklı derinliklerinden özellik alınır.
#   "orta": ağın ortasındaki evrişim bloğu (genel desenler: kenar, doku) → küresel ortalama havuzlama
#   "son" : sınıflandırıcıdan hemen önceki katman (ImageNet'e özgü, daha soyut)
KATMANLAR = ["orta", "son"]
PAKET = 128
CIKTI = os.path.join(VERI, "cnn_ozellik")
RAPOR = os.path.join(ANA_KLASOR, "reports", "model")
CIHAZ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AGIRLIK = "DEFAULT"             # ImageNet ağırlıkları; yalnızca kod testi için None (rastgele ağırlık)


# ============================================================================
# 1) PENCERE → GÖRÜNTÜ
# ============================================================================
def gaf(x):
    # x: (pencere, adım) tek kanal. GASF: değerler pencere içinde [−1, 1]'e ölçeklenir, φ = arccos(x),
    # G[i, j] = cos(φ_i + φ_j) → (pencere, adım, adım). Sabit pencere (ör. takılma) → bütün değerler 0 kabul edilir.
    mn, mx = x.min(1, keepdims=True), x.max(1, keepdims=True)
    aralik = mx - mn
    olcekli = np.where(aralik > 1e-9, 2 * (x - mn) / np.where(aralik > 1e-9, aralik, 1) - 1, 0.0)
    olcekli = np.clip(olcekli, -1, 1)
    sin = np.sqrt(np.clip(1 - olcekli ** 2, 0, 1))
    return olcekli[:, :, None] * olcekli[:, None, :] - sin[:, :, None] * sin[:, None, :]


def pdm_it(x):
    # Danışmanın PdM-IT dönüşümü — makalenin tam metni alınınca doldurulacak (giriş/çıkış biçimi gaf() ile aynı)
    raise NotImplementedError("PdM-IT ayrıntıları makaleden alınınca eklenecek; şimdilik DONUSUM = 'gaf'")


def goruntu(dizi):
    # dizi: (pencere, 60, kanal) → (pencere, 3, 224, 224) ImageNet biçiminde tensör.
    # Her kanalın 60×60 görüntüsü bir mozaiğe yerleştirilir (18 kanal → 4 satır × 5 sütun), sonra 224×224'e
    # büyütülür ve 3 renk kanalına kopyalanır. BİZİM KARARIMIZ: bütün sinyaller TEK görüntüde → pencere başına
    # tek CNN geçişi (araçta 18 ayrı geçişten çok daha hafif).
    d = gaf if DONUSUM == "gaf" else pdm_it
    n, t, k = dizi.shape
    sutun = int(np.ceil(np.sqrt(k)))
    satir = int(np.ceil(k / sutun))
    mozaik = np.zeros((n, satir * t, sutun * t), dtype=np.float32)
    for c in range(k):
        r, s = divmod(c, sutun)
        mozaik[:, r * t:(r + 1) * t, s * t:(s + 1) * t] = d(dizi[:, :, c])
    g = torch.as_tensor(mozaik)[:, None]                                   # (n, 1, H, W), değerler [−1, 1]
    g = F.interpolate(g, size=(224, 224), mode="bilinear", align_corners=False)
    g = (g + 1) / 2                                                         # [0, 1]
    ort = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)              # ImageNet normalizasyonu
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (g.repeat(1, 3, 1, 1) - ort) / std


# ============================================================================
# 2) CNN'DEN ÖZELLİK ÇIKARMA
# ============================================================================
def ag_yukle(ad):
    w = None if AGIRLIK is None else AGIRLIK
    return getattr(tvm, ad)(weights=w).eval().to(CIHAZ)


def cikarici(ad, ag, katman):
    # (görüntü paketi) → (paket, özellik) döndüren fonksiyon. Katman seçimleri BİZİM KARARIMIZ (yaygın kesim noktaları).
    gap = lambda h: h.mean((2, 3))
    if ad in ("alexnet", "vgg16"):
        if katman == "orta":
            kes = 8 if ad == "alexnet" else 23          # AlexNet: 3. evrişim · VGG16: 4. blok sonu
            return lambda x: gap(ag.features[:kes](x))
        return lambda x: ag.classifier[:5](torch.flatten(ag.avgpool(ag.features(x)), 1))   # fc7 (4096)
    if ad == "resnet18":
        def ileri(x, son):
            h = ag.maxpool(ag.relu(ag.bn1(ag.conv1(x))))
            h = ag.layer3(ag.layer2(ag.layer1(h)))
            return gap(ag.layer4(h)) if son else gap(h)                                  # 512 / 256
        return lambda x: ileri(x, katman == "son")
    if ad == "mobilenet_v2":
        return lambda x: gap(ag.features(x) if katman == "son" else ag.features[:10](x))  # 1280 / 64
    raise ValueError(ad)


if __name__ == "__main__":
    oz = pd.read_csv(os.path.join(VERI, "pencereler_ozellik.csv"), sep=";", usecols=["dosya"], low_memory=False)
    d = np.load(os.path.join(VERI, "pencereler_ham.npz"))
    dizi = d["X_ham"] if KANALLAR == "ham" else np.concatenate([d["X_ham"], d["X_fizik"]], axis=2)
    assert len(dizi) == len(oz), "pencereler_ham.npz ile pencereler_ozellik.csv uyuşmuyor"
    dizi = np.nan_to_num(dizi.astype(np.float32))
    os.makedirs(CIKTI, exist_ok=True)
    os.makedirs(RAPOR, exist_ok=True)
    torch.manual_seed(SEED)
    print(f"Pencere: {len(dizi)}  kanal: {dizi.shape[2]} ({KANALLAR})  dönüşüm: {DONUSUM}  cihaz: {CIHAZ}\n")

    maliyet = []
    for ad in MODELLER:
        ag = None
        for katman in KATMANLAR:
            yol = os.path.join(CIKTI, f"{ad}_{katman}.npy")
            if os.path.exists(yol):
                print(f"  {ad:13s} {katman:4s} zaten var → atlandı")
                continue
            ag = ag or ag_yukle(ad)
            f = cikarici(ad, ag, katman)
            parcalar, sure_ag = [], 0.0
            t0 = time.time()
            with torch.no_grad():
                for i in range(0, len(dizi), PAKET):
                    x = goruntu(dizi[i:i + PAKET]).to(CIHAZ)
                    t1 = time.time()
                    parcalar.append(f(x).float().cpu().numpy().astype(np.float16))
                    if CIHAZ.type == "cuda":
                        torch.cuda.synchronize()
                    sure_ag += time.time() - t1
            X = np.concatenate(parcalar)
            np.save(yol + ".tmp.npy", X)
            os.replace(yol + ".tmp.npy", yol)               # yarım dosya kalmasın
            maliyet.append({"model": ad, "katman": katman, "ozellik_sayisi": X.shape[1],
                            "parametre_milyon": sum(p.numel() for p in ag.parameters()) / 1e6,
                            "ms_pencere_ag": sure_ag / len(dizi) * 1000,
                            "ms_pencere_toplam": (time.time() - t0) / len(dizi) * 1000, "cihaz": str(CIHAZ)})
            print(f"  {ad:13s} {katman:4s} → {X.shape[1]:5d} özellik  "
                  f"({maliyet[-1]['ms_pencere_ag']:.2f} ms/pencere, {time.time() - t0:.0f} s)", flush=True)
        del ag
    if maliyet:
        m = pd.DataFrame(maliyet)
        yol = os.path.join(RAPOR, "cnn_maliyet.csv")
        if os.path.exists(yol):
            m = pd.concat([pd.read_csv(yol, sep=";"), m]).drop_duplicates(["model", "katman"], keep="last")
        m.to_csv(yol, sep=";", index=False)
        print("\n" + m.round(3).to_string(index=False))
    print(f"\nKaydedildi: {CIKTI}/  ve  reports/model/cnn_maliyet.csv (model boyutu ve hız)")
