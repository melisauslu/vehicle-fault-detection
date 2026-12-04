import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

# İSTATİSTİKSEL AYKIRI DEĞER ANALİZİ (keşifsel veri analizi)
# Yöntem ders notundaki sırayla [PythonIleVeriBilimi06, 1. Aykırı Gözlem]:
#   1) Tek değişkenli: kutu grafiği + IQR kuralı (alt = Q1 − 1.5·IQR, üst = Q3 + 1.5·IQR)
#   2) Çok değişkenli: Local Outlier Factor (n_neighbors = 20, contamination = 0.1 — ders notundaki değerler)
# Bu analiz daha önce yapılan FİZİK KURALI kontrollerini tamamlar:
#   check_outliers.py (fiziksel sınırlar), check_physics.py (WMO adım + süreklilik testi),
#   find_bad_segments.py (tutarsız bölümler) → prepare_data.py'deki kırpmalar bunlara dayanır.
# BİZİM KARARLARIMIZ:
#   - Yalnızca EĞİTİM sürüşleri, yalnızca SAĞLAM veri (data/clean_B), 1 Hz → test sürüşlerine dokunulmaz.
#   - Aykırılar SİLİNMEZ ve DOLDURULMAZ, yalnızca raporlanır. Neden: arıza tespiti projesinde "aykırı" çoğu
#     zaman gerçek bir durumdur (sert hızlanmada −400 A, ısıtıcı ilk açılışta 7 kW, soğuk başlangıçta düşük su
#     sıcaklığı). Bunları silmek modele gerçek sürüşü değil "ortalama sürüşü" öğretir ve arızaları da (zaten
#     aykırı görünürler) gizleyebilir. Ders notundaki silme / ortalama ile doldurma / baskılama yöntemleri
#     bu yüzden UYGULANMAZ — yalnızca ne kadar aykırı olduğu ve NEREDE olduğu (sürüş başı mı?) incelenir.

V_BAT, I_BAT, T_BAT, SOC = "Battery Voltage [V]", "Battery Current [A]", "Battery Temperature [°C]", "SoC [%]"
ISI_P, ISTENEN = "Heating Power LIN [W]", "Requested Heating Power [W]"
ISI_V, ISI_I = "Heater Voltage [V]", "Heater Current [A]"
GIRIS, CIKIS = "Temperature Coolant Heater Inlet [°C]", "Temperature Coolant Heater Outlet [°C]"
DEBI, HIZ, DIS = "Coolant Volume Flow +500 [l/h]", "Velocity [km/h]", "Ambient Temperature [°C]"
KISA = {V_BAT: "bat_V", I_BAT: "bat_I", T_BAT: "bat_T", SOC: "SoC", ISI_P: "isitici_P", ISTENEN: "istenen_P",
        ISI_V: "isitici_V", ISI_I: "isitici_I", GIRIS: "su_giris_T", CIKIS: "su_cikis_T", DEBI: "debi",
        HIZ: "hiz", DIS: "dis_T"}

SEYREKLESTIR = 10          # 10 Hz → 1 Hz
LOF_ORNEK = 20000          # LOF bütün satırlarda yavaş → rastgele alt örnek
LOF_KOMSU = 20             # ders notundaki değer
LOF_ORAN = 0.1             # ders notundaki değer (contamination): en aykırı %10 işaretlenir
SURUS_BASI_DK = 5          # "sürüş başı" = ilk 5 dakika (soğuk başlangıç)
SEED = 42
RAPOR = "reports/aykiri"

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
    d = pd.read_csv(f, sep=";", encoding="utf-8", usecols=["Time [s]"] + list(KISA)).iloc[::SEYREKLESTIR]
    d["surus"] = ad
    parcalar.append(d)
df = pd.concat(parcalar, ignore_index=True).rename(columns=KISA)
adlar = list(KISA.values())
df["surus_basi"] = df["Time [s]"] < SURUS_BASI_DK * 60
rng = np.random.default_rng(SEED)
os.makedirs(RAPOR, exist_ok=True)
pd.set_option("display.width", 220)
print(f"Eğitim sürüşü: {df['surus'].nunique()}  |  satır (1 Hz): {len(df)}  |  "
      f"sürüş başı (ilk {SURUS_BASI_DK} dk) payı: %{100 * df['surus_basi'].mean():.1f}\n")

# ============================================================================
# 1) TEK DEĞİŞKENLİ: IQR kuralı
# ============================================================================
X = df[adlar]
Q1, Q3 = X.quantile(0.25), X.quantile(0.75)
IQR = Q3 - Q1
alt_sinir, ust_sinir = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
aykiri_tf = (X < alt_sinir) | (X > ust_sinir)

tablo = pd.DataFrame({
    "Q1": Q1, "Q3": Q3, "IQR": IQR, "alt_sinir": alt_sinir, "ust_sinir": ust_sinir,
    "min": X.min(), "max": X.max(),
    "aykiri_alt_%": 100 * (X < alt_sinir).mean(), "aykiri_ust_%": 100 * (X > ust_sinir).mean(),
    "aykiri_%": 100 * aykiri_tf.mean(),
    # aykırıların ne kadarı sürüş başında? (sürüş başının genel payıyla karşılaştır)
    "aykirinin_surus_basi_%": [100 * df.loc[aykiri_tf[s], "surus_basi"].mean() if aykiri_tf[s].any() else np.nan
                               for s in adlar],
    "aykiri_olan_surus": [df.loc[aykiri_tf[s], "surus"].nunique() for s in adlar],
}).round(2)
tablo.to_csv(f"{RAPOR}/iqr_aykiri.csv", sep=";")
print("=== 1) Tek değişkenli aykırılar: IQR kuralı (Q1 − 1.5·IQR, Q3 + 1.5·IQR) ===")
print(tablo.to_string())
print(f"\nEn az bir sensörde aykırı olan satır: %{100 * aykiri_tf.any(axis=1).mean():.1f}  "
      f"(ders notundaki gibi silinseydi bu kadar veri kaybolurdu)")
print("Not: IQR sıfır olan sensörde (değer neredeyse hep aynı) her farklı değer 'aykırı' sayılır → yorumlarken dikkat.")

print("\nAykırıların sürüşlere dağılımı (en çok aykırı içeren 10 sürüş, % satır):")
surus_payi = (aykiri_tf.any(axis=1).groupby(df["surus"]).mean() * 100).sort_values(ascending=False).round(1)
print(surus_payi.head(10).to_string())
surus_payi.to_csv(f"{RAPOR}/iqr_surus_payi.csv", sep=";", header=["aykiri_satir_%"])

# ============================================================================
# 2) ÇOK DEĞİŞKENLİ: Local Outlier Factor
#    Tek tek normal görünen ama BİRLİKTE alışılmadık olan durumlar (ör. yüksek ısıtıcı gücü + düşük debi).
#    LOF mesafeye dayandığı için önce standartlaştırma (z-skoru) — yoksa büyük sayılı sensör (W) baskın olur.
# ============================================================================
print(f"\n=== 2) Çok değişkenli aykırılar: Local Outlier Factor (n_neighbors={LOF_KOMSU}, "
      f"contamination={LOF_ORAN}, {LOF_ORNEK} rastgele satır) ===")
secim = rng.choice(len(df), size=min(LOF_ORNEK, len(df)), replace=False)
o = df.iloc[secim].reset_index(drop=True)
Z = StandardScaler().fit_transform(o[adlar])
lof = LocalOutlierFactor(n_neighbors=LOF_KOMSU, contamination=LOF_ORAN)
etiket = lof.fit_predict(Z)                          # −1 = aykırı, 1 = normal
skor = lof.negative_outlier_factor_
o["lof_skor"], o["lof_aykiri"] = skor, etiket == -1
esik_deger = np.sort(skor)[int(LOF_ORAN * len(skor))]
print(f"Eşik değer (skor < eşik → aykırı): {esik_deger:.3f}   |   en düşük 5 skor: {np.round(np.sort(skor)[:5], 2)}")

ayk, nor = o[o["lof_aykiri"]], o[~o["lof_aykiri"]]
print(f"Aykırıların sürüş başında olma payı: %{100 * ayk['surus_basi'].mean():.1f}  "
      f"(normal satırlarda %{100 * nor['surus_basi'].mean():.1f})")
# Hangi sensörler aykırılığı belirliyor? Aykırı satırların ortalaması normallerden kaç std uzak
z = pd.DataFrame(Z, columns=adlar)
fark = (z[o["lof_aykiri"]].mean() - z[~o["lof_aykiri"]].mean()).sort_values(key=abs, ascending=False)
print("\nAykırı satırları en çok ayıran sensörler (ortalama farkı, std biriminde):")
print(fark.round(2).to_string())
lof_surus = (o.groupby("surus")["lof_aykiri"].mean() * 100).sort_values(ascending=False).round(1)
print("\nLOF aykırılarının en çok olduğu 10 sürüş (% satır):")
print(lof_surus.head(10).to_string())
o.sort_values("lof_skor").head(50).round(3).to_csv(f"{RAPOR}/lof_en_aykiri_50.csv", sep=";", index=False)
pd.DataFrame({"fark_std": fark}).round(3).to_csv(f"{RAPOR}/lof_sensor_etkisi.csv", sep=";")

# ============================================================================
# 3) GRAFİKLER
# ============================================================================
fig, eksen = plt.subplots(3, 5, figsize=(20, 11))
for e, s in zip(eksen.flat, adlar):
    sns.boxplot(y=df[s], ax=e, color="#9ecae1", fliersize=1)
    e.set_title(f"{s}  (aykırı %{tablo.loc[s, 'aykiri_%']:.1f})")
    e.set_ylabel("")
for e in eksen.flat[len(adlar):]:
    e.axis("off")
plt.suptitle("Sensör kutu grafikleri — 28 eğitim sürüşü, sağlam veri, 1 Hz (noktalar: IQR kuralına göre aykırı)")
plt.tight_layout()
plt.savefig(f"{RAPOR}/kutu_grafikleri.png", dpi=130)
plt.close()

plt.figure(figsize=(9, 5))
plt.hist(skor, bins=100, color="#9ecae1")
plt.axvline(esik_deger, color="red", label=f"eşik ({esik_deger:.2f}) — en aykırı %{100 * LOF_ORAN:.0f}")
plt.yscale("log")
plt.xlabel("LOF skoru (negative_outlier_factor_; küçük = daha aykırı)")
plt.ylabel("satır sayısı (log)")
plt.legend()
plt.title("Local Outlier Factor skor dağılımı")
plt.tight_layout()
plt.savefig(f"{RAPOR}/lof_skorlari.png", dpi=130)
plt.close()

print(f"\nKaydedildi ({RAPOR}/): kutu_grafikleri.png, lof_skorlari.png, iqr_aykiri.csv, iqr_surus_payi.csv, "
      f"lof_sensor_etkisi.csv, lof_en_aykiri_50.csv")
print("Aykırılar SİLİNMEDİ — yalnızca raporlandı (gerekçe dosyanın başında).")
