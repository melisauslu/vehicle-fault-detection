import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# SENSÖRLER ARASI KORELASYON ANALİZİ (keşifsel veri analizi)
# Yöntem ders notundaki sırayla [PythonIleVeriBilimi05, 5.6 Korelasyon Analizi; PythonIleVeriBilimi08]:
#   1) Normallik varsayımı (Shapiro-Wilk) → sağlanmıyorsa Pearson yerine Spearman (ve yedek olarak Kendall)
#   2) Korelasyon matrisi (df.corr) + ısı haritası + dağılım grafikleri (pairplot)
#   3) Anlamlılık: H0 = korelasyon yok, H1 = korelasyon var, p < 0.05 → H0 reddedilir
# BİZİM KARARLARIMIZ:
#   - Yalnızca EĞİTİM sürüşleri (split.csv), yalnızca SAĞLAM veri (data/clean_B) → test sürüşlerine dokunulmaz
#   - 10 Hz → 1 Hz (her 10. satır): ardışık satırlar neredeyse aynı, 10 kat fazla satır bilgi eklemiyor
#   - p-değeri SÜRÜŞ BAZINDA: aynı sürüşün ardışık saniyeleri birbirinden bağımsız değil (otokorelasyon).
#     Bütün satırlarla hesaplanan p-değeri her zaman ≈ 0 çıkar ve yanıltır. Bunun yerine her sürüşte ayrı
#     Spearman ρ hesaplanır; 28 sürüşün ρ değerleri sıfırdan farklı mı → Wilcoxon işaretli sıralar testi
#     (28 sürüş birbirinden bağımsız sayılır).

V_BAT, I_BAT, T_BAT, SOC = "Battery Voltage [V]", "Battery Current [A]", "Battery Temperature [°C]", "SoC [%]"
ISI_P, ISTENEN = "Heating Power LIN [W]", "Requested Heating Power [W]"
ISI_V, ISI_I = "Heater Voltage [V]", "Heater Current [A]"
GIRIS, CIKIS = "Temperature Coolant Heater Inlet [°C]", "Temperature Coolant Heater Outlet [°C]"
DEBI, HIZ, DIS = "Coolant Volume Flow +500 [l/h]", "Velocity [km/h]", "Ambient Temperature [°C]"
SENSORLER = [V_BAT, I_BAT, T_BAT, SOC, ISI_P, ISTENEN, ISI_V, ISI_I, GIRIS, CIKIS, DEBI, HIZ, DIS]   # modelin 13 ham sinyali
KISA = {V_BAT: "bat_V", I_BAT: "bat_I", T_BAT: "bat_T", SOC: "SoC", ISI_P: "isitici_P", ISTENEN: "istenen_P",
        ISI_V: "isitici_V", ISI_I: "isitici_I", GIRIS: "su_giris_T", CIKIS: "su_cikis_T", DEBI: "debi",
        HIZ: "hiz", DIS: "dis_T"}

SEYREKLESTIR = 10          # 10 Hz → 1 Hz
SHAPIRO_ORNEK = 5000       # Shapiro-Wilk en fazla 5000 örnekte güvenilir (scipy uyarısı)
KENDALL_ORNEK = 20000      # Kendall yavaş → rastgele alt örnek
PAIRPLOT_ORNEK = 2000
PAIRPLOT_SENSORLER = ["bat_V", "bat_I", "SoC", "isitici_P", "isitici_V", "su_cikis_T"]
GUCLU = 0.8                # |ρ| ≥ 0.8 → "güçlü ilişki" (yaygın eşik; BİZİM KARARIMIZ)
SEED = 42
RAPOR = "reports/korelasyon"

# ============================================================================
# VERİ: yalnızca eğitim sürüşleri, sağlam, 1 Hz
# ============================================================================
bolum = pd.read_csv("split.csv", sep=";")
egitim = set(bolum.loc[bolum["grup"] == "egitim", "dosya"])
parcalar = []
for f in sorted(glob.glob("data/clean_B/*.csv")):
    ad = os.path.basename(f)
    if ad not in egitim:
        continue
    d = pd.read_csv(f, sep=";", encoding="utf-8", usecols=SENSORLER).iloc[::SEYREKLESTIR]
    d["surus"] = ad
    parcalar.append(d)
df = pd.concat(parcalar, ignore_index=True).rename(columns=KISA)
adlar = list(KISA.values())
rng = np.random.default_rng(SEED)
os.makedirs(RAPOR, exist_ok=True)
pd.set_option("display.width", 220)

print(f"Eğitim sürüşü: {df['surus'].nunique()}  |  satır (1 Hz): {len(df)}  |  sensör: {len(adlar)}\n")
print(df[adlar].describe().T.round(2).to_string())

# ============================================================================
# 1) VARSAYIM KONTROLÜ: normallik (Shapiro-Wilk)
#    H0: dağılım normal  |  p < 0.05 → normal değil → Pearson yerine Spearman
# ============================================================================
print("\n=== 1) Normallik testi (Shapiro-Wilk, her sensör için 5000 rastgele örnek) ===")
normallik = []
for s in adlar:
    x = df[s].dropna().to_numpy()
    x = x[rng.choice(len(x), size=min(SHAPIRO_ORNEK, len(x)), replace=False)]
    w, p = stats.shapiro(x)
    normallik.append({"sensor": s, "W": round(w, 4), "p": p, "normal_mi": "evet" if p >= 0.05 else "hayır"})
normallik = pd.DataFrame(normallik)
print(normallik.to_string(index=False, formatters={"p": "{:.1e}".format}))
normal_sayisi = (normallik["normal_mi"] == "evet").sum()
print(f"→ {normal_sayisi}/{len(adlar)} sensör normal dağılıyor. "
      + ("Varsayım sağlanmadığından ANA ÖLÇÜT: Spearman (Pearson yalnızca karşılaştırma için)."
         if normal_sayisi < len(adlar) else "Pearson kullanılabilir."))

# ============================================================================
# 2) KORELASYON MATRİSLERİ (bütün eğitim satırları, 1 Hz)
# ============================================================================
pearson = df[adlar].corr(method="pearson")
spearman = df[adlar].corr(method="spearman")
ornek = df[adlar].iloc[rng.choice(len(df), size=min(KENDALL_ORNEK, len(df)), replace=False)]
kendall = ornek.corr(method="kendall")
for ad, m in [("pearson", pearson), ("spearman", spearman), ("kendall", kendall)]:
    m.round(3).to_csv(f"{RAPOR}/korelasyon_{ad}.csv", sep=";")
print("\n=== 2) Spearman korelasyon matrisi ===")
print(spearman.round(2).to_string())

# ============================================================================
# 3) ANLAMLILIK — sürüş bazında (her sürüş ayrı ρ → 28 değer → Wilcoxon, H0: ortanca ρ = 0)
# ============================================================================
print("\n=== 3) Sürüş bazında anlamlılık (her sürüşte ayrı Spearman ρ) ===")
satirlar = []
suruslar = list(df.groupby("surus"))
for i, a in enumerate(adlar):
    for b in adlar[i + 1:]:
        rho = []
        for _, d in suruslar:
            if d[a].nunique() > 1 and d[b].nunique() > 1:          # sürüşte sabit kalan sensör → ρ tanımsız
                rho.append(stats.spearmanr(d[a], d[b])[0])
        rho = np.array([r for r in rho if np.isfinite(r)])
        if len(rho) < 5:
            continue
        p = stats.wilcoxon(rho)[1] if np.any(rho != 0) else 1.0
        isaret = np.sign(np.median(rho))
        satirlar.append({"sensor_1": a, "sensor_2": b,
                         "rho_tum_veri": spearman.loc[a, b], "rho_surus_ortanca": np.median(rho),
                         "rho_surus_min": rho.min(), "rho_surus_max": rho.max(),
                         "ayni_yonde_surus": f"{int(np.sum(np.sign(rho) == isaret))}/{len(rho)}",
                         "wilcoxon_p": p, "anlamli": "evet" if p < 0.05 else "hayır"})
ciftler = pd.DataFrame(satirlar)
ciftler["mutlak"] = ciftler["rho_tum_veri"].abs()
ciftler = ciftler.sort_values("mutlak", ascending=False).drop(columns="mutlak")
yuvarla = {c: 3 for c in ciftler.columns if c.startswith("rho")}          # p-değeri yuvarlanmaz (çok küçük olabilir)
ciftler.round(yuvarla).to_csv(f"{RAPOR}/korelasyon_ciftler.csv", sep=";", index=False)
bicim = {"wilcoxon_p": "{:.1e}".format}

guclu = ciftler[ciftler["rho_tum_veri"].abs() >= GUCLU]
print(f"\nGüçlü ilişkili çiftler (|ρ| ≥ {GUCLU}) — birbirini kontrol edebilecek / tekrar eden sensörler:")
print(guclu.round(yuvarla).to_string(index=False, formatters=bicim) if len(guclu) else "  yok")

# Bütün veride ρ ≈ 0 olması ilişki yok demek DEĞİL: sürüş içinde güçlü olup sürüşler arasında birbirini
# götürebilir (ör. her sürüşte aynı yönde ama sürüşlerin başlangıç seviyeleri farklı). Bu yüzden iki liste:
gizli = ciftler[(ciftler["rho_tum_veri"].abs() < 0.2) & (ciftler["rho_surus_ortanca"].abs() >= 0.4)]
print("\nGİZLİ İLİŞKİLER: bütün veride zayıf (|ρ| < 0.2) ama sürüş içinde belirgin (|ortanca ρ| ≥ 0.4):")
print(gizli.round(yuvarla).to_string(index=False, formatters=bicim) if len(gizli) else "  yok")
bagimsiz = ciftler.assign(m=ciftler["rho_surus_ortanca"].abs()).sort_values("m").drop(columns="m").head(10)
print("\nEn bağımsız 10 çift (sürüş içi ortanca ρ en küçük — birbirinden farklı bilgi taşıyan sensörler):")
print(bagimsiz.round(yuvarla).to_string(index=False, formatters=bicim))
fark = (pearson - spearman).abs().where(np.triu(np.ones(pearson.shape, bool), 1)).stack().sort_values(ascending=False)
print("\nPearson ile Spearman'ın en çok ayrıştığı 5 çift (ilişki doğrusal değil ya da aykırı değer etkisi):")
for (a, b), v in fark.head(5).items():
    print(f"  {a:12s} – {b:12s}  Pearson {pearson.loc[a, b]:+.2f}  Spearman {spearman.loc[a, b]:+.2f}")

# ============================================================================
# 4) GRAFİKLER
# ============================================================================
ust_ucgen = np.triu(np.ones_like(spearman, dtype=bool), 1)
for ad, m in [("spearman", spearman), ("pearson", pearson)]:
    plt.figure(figsize=(11, 9))
    sns.heatmap(m, mask=ust_ucgen, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True,
                cbar_kws={"label": f"{ad.capitalize()} korelasyonu"})
    plt.title(f"Sensörler arası {ad.capitalize()} korelasyonu (28 eğitim sürüşü, sağlam veri, 1 Hz)")
    plt.tight_layout()
    plt.savefig(f"{RAPOR}/korelasyon_{ad}.png", dpi=150)
    plt.close()

sns.pairplot(df[PAIRPLOT_SENSORLER].iloc[rng.choice(len(df), size=min(PAIRPLOT_ORNEK, len(df)), replace=False)],
             kind="reg", plot_kws={"scatter_kws": {"s": 3, "alpha": 0.3}, "line_kws": {"color": "red"}})
plt.savefig(f"{RAPOR}/dagilim_grafikleri.png", dpi=120)
plt.close()

print(f"\nKaydedildi ({RAPOR}/): korelasyon_spearman.png, korelasyon_pearson.png, dagilim_grafikleri.png, "
      f"korelasyon_spearman.csv, korelasyon_pearson.csv, korelasyon_kendall.csv, korelasyon_ciftler.csv")
