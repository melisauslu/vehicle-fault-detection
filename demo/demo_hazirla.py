import json
import os
import sys
import time
from collections import Counter
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from xgboost import XGBClassifier

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(KOK, "model"))
from ortak import fizik_ekle

# DEMO ARAYÜZÜ — "araç ekranı" (sunumdaki Mimari 2) için küçük bir gösterim.
# Bir test sürüşü seçilir, sürüş gerçek zamanlıymış gibi oynatılır; model 5 saniyede bir son 30 saniyeye bakar.
# Alarm kuralı son testtekiyle aynı: art arda N pencere "arıza" → alarm; teşhis = o N penceredeki en sık arıza tipi.
# Yalnızca 7 TEST sürüşü listelenir (model bunları eğitimde hiç görmedi). Bu bir değerlendirme değil, gösterimdir:
# sonuçlar son testteki tahminlerle aynıdır, hiçbir ayar burada seçilmez.
# Önce: veri_hazirla.py ve demo/demo_hazirla.py çalışmış olmalı.  Açmak için:  streamlit run demo/arayuz.py
# Not: pencere özellikleri (yalnızca o ana kadarki veriden hesaplanan) veri_hazirla.py'den okunur; model her
#      pencerenin kararını o anda verir gibi gösterilir.

VERI, DEMO = os.path.join(KOK, "data", "model"), os.path.join(KOK, "data", "demo")
TEMIZ, ARIZALI = os.path.join(KOK, "data", "clean_B"), os.path.join(KOK, "data", "faulty")
DT = 0.1
GOSTER = {"Battery Voltage [V]": "Batarya gerilimi [V]", "Battery Current [A]": "Batarya akımı [A]",
          "Battery Temperature [°C]": "Batarya sıcaklığı [°C]", "Heating Power LIN [W]": "Isıtıcı gücü [W]"}
TIP = {"saglam": "Sağlam", "surukleme": "Sürüklenme", "sabit_kayma": "Sabit kayma", "kazanc": "Kazanç hatası",
       "dogruluk_kaybi": "Doğruluk kaybı", "takilma": "Takılma", "tam_ariza": "Tam arıza",
       "isitici_guc_kaybi": "Isıtıcı güç kaybı", "pompa_debi_kaybi": "Pompa debi kaybı",
       "batarya_direnc_artisi": "Batarya direnç artışı"}
SENSOR = {"Battery Voltage [V]": "batarya gerilimi", "Battery Current [A]": "batarya akımı",
          "Battery Temperature [°C]": "batarya sıcaklığı", "Heating Power LIN [W]": "ısıtıcı",
          "Coolant Volume Flow +500 [l/h]": "pompa"}
BILESEN = {"isitici_guc_kaybi", "pompa_debi_kaybi", "batarya_direnc_artisi"}
YESIL, MOR, ACIK_MOR, GRI = "#22c55e", "#a855f7", "#d8b4fe", "#9ca3af"   # renkler: siyah zemin, yeşil, mor
# (siyah zemin .streamlit/config.toml'dan gelir; arayüz proje klasöründen açılmalı)

st.set_page_config(page_title="Arıza Teşhisi Demo", layout="wide")


@st.cache_resource
def model_yukle():
    if not os.path.exists(os.path.join(DEMO, "xgboost_model.json")):
        st.error("Model bulunamadı. Önce PyCharm'da demo/demo_hazirla.py dosyasını çalıştır.")
        st.stop()
    m = XGBClassifier()
    with open(os.path.join(DEMO, "xgboost_model.json"), "rb") as f:   # dosyayı Python okur (Windows'ta XGBoost'un
        m.load_model(bytearray(f.read()))                             # kendi dosya açması Türkçe hata verebiliyor)
    with open(os.path.join(DEMO, "model_bilgi.json"), encoding="utf-8") as f:
        return m, json.load(f)


@st.cache_data
def pencereleri_yukle(sabitler):
    oz = pd.read_csv(os.path.join(VERI, "pencereler_ozellik.csv"), sep=";", low_memory=False)
    oz = oz[oz["kat"] == -1]                                   # yalnızca 7 test sürüşü
    sab = {"K": sabitler["K"], "Q": sabitler["Q"], "R_fit": np.array(sabitler["R_fit"])}
    return fizik_ekle(oz, sab)                                 # sabitler eğitim sürüşlerinden (demo_hazirla.py)


@st.cache_data
def ariza_listesi(test_dosyalari):
    l = pd.read_csv(os.path.join(ARIZALI, "ariza_listesi.csv"), sep=";")
    return l[l["dosya"].isin(test_dosyalari)]


@st.cache_data
def ham_sinyal(yol):
    d = pd.read_csv(yol, sep=";", usecols=lambda c: c in GOSTER or c == "ariza")
    d = d.iloc[::10].copy()                                   # grafik için 1 Hz yeterli
    d["dakika"] = d.index * DT / 60
    return d


def yer_adi(r):
    yer = SENSOR.get(r["ariza_sinyali"], r["ariza_sinyali"])
    siddet = "" if pd.isna(r["ariza_siddeti"]) or r["ariza_tipi"] in BILESEN else f" · L = {r['ariza_siddeti']:g}"
    return f"{yer} ({'bileşen' if r['ariza_tipi'] in BILESEN else 'sensör'}){siddet}"


model, mb = model_yukle()
oz = pencereleri_yukle(mb["sabitler"])
liste = ariza_listesi(sorted(oz["dosya"].unique()))
surusler = sorted(oz.loc[oz["ariza"] == 0, "surus"].unique())

# ---------------------------------------------------------------------------- yan panel
st.sidebar.header("Sürüş seçimi")
surus = st.sidebar.selectbox("1) Test sürüşü", surusler, format_func=lambda d: d[:-4])
bu = liste[liste["kaynak"] == surus]
tipler = ["saglam"] + sorted(bu["ariza_tipi"].unique(), key=lambda t: TIP[t])
tip = st.sidebar.selectbox("2) Arıza", tipler, format_func=lambda t: "Arızasız (sağlam sürüş)" if t == "saglam"
                           else TIP[t], help="Bu sürüşe eklenmiş arızalar listelenir")
if tip == "saglam":
    sec = {"dosya": surus, "surus": surus, "ariza_tipi": "saglam"}
else:
    adaylar = [r._asdict() for r in bu[bu["ariza_tipi"] == tip].itertuples(index=False)]
    sec = adaylar[0] if len(adaylar) == 1 else st.sidebar.selectbox("3) Hangi sensör / şiddet", adaylar,
                                                                     format_func=yer_adi)
    sec["surus"] = sec["kaynak"]
    st.sidebar.caption(f"Arıza yeri: {yer_adi(sec)}")
gercegi_goster = st.sidebar.checkbox("Gerçek durumu göster", value=True,
                                     help="Kapalıyken arızanın türü ve başladığı an sona kadar gizlenir")
hiz = st.sidebar.select_slider("Oynatma hızı", ["Yavaş", "Normal", "Hızlı"], value="Normal")
bekle = {"Yavaş": 0.4, "Normal": 0.12, "Hızlı": 0.02}[hiz]
oynat = st.sidebar.button("▶ Oynat", type="primary", use_container_width=True)
sona = st.sidebar.button("⏭ Sonucu göster", use_container_width=True)
st.sidebar.caption(f"Model: XGBoost · {mb['egitim_surus']} eğitim sürüşü · {len(mb['kolonlar'])} özellik · "
                   f"alarm: art arda {mb['N']} pencere ({(mb['N'] - 1) * 5} s)")

# ---------------------------------------------------------------------------- seçilen sürüşün pencereleri
ariza_var = sec["ariza_tipi"] != "saglam"
if ariza_var:
    sonra = oz[oz["dosya"] == sec["dosya"]]
    # arızadan önceki kısım temiz sürüşle birebir aynı → o pencereler temiz sürüşten alınır
    once = oz[(oz["dosya"] == sec["surus"]) & (oz["pencere_bitis_s"] < sonra["pencere_bitis_s"].min())]
    p = pd.concat([once, sonra]).sort_values("pencere_bitis_s")
    ham = ham_sinyal(os.path.join(ARIZALI, sec["dosya"]))
    baslangic_dk = ham.loc[ham["ariza"] == 1, "dakika"].min()
else:
    p = oz[oz["dosya"] == sec["dosya"]].sort_values("pencere_bitis_s")
    ham = ham_sinyal(os.path.join(TEMIZ, sec["dosya"]))
    baslangic_dk = None

siniflar = np.array(mb["siniflar"])
olasilik = model.predict_proba(p[mb["kolonlar"]].to_numpy(np.float32))
tahmin = siniflar[olasilik.argmax(1)]
guven = olasilik.max(1)
dakika = p["pencere_bitis_s"].to_numpy() / 60

# alarm kuralı: art arda N pencere "sağlam değil" → alarm (bir kez verilince sürüş sonuna kadar kalır)
N, ardisik, alarm_i, teshis = mb["N"], np.zeros(len(p), int), None, None
for i, t in enumerate(tahmin):
    ardisik[i] = (ardisik[i - 1] + 1 if i else 1) if t != "saglam" else 0
    if alarm_i is None and ardisik[i] >= N:
        alarm_i = i
        teshis = Counter(tahmin[i - N + 1:i + 1]).most_common(1)[0][0]

# ---------------------------------------------------------------------------- ekran
st.markdown(f"""<style>
.kutu {{padding: 0.8rem 1rem; border-radius: 0.5rem; font-size: 1.1rem; margin: 0.3rem 0 0.8rem 0;}}
.normal {{border: 2px solid {YESIL}; color: {YESIL};}}
.suphe {{border: 2px dashed {MOR}; color: {ACIK_MOR};}}
.alarm {{background: {MOR}; color: #000; font-weight: 700;}}
</style>""", unsafe_allow_html=True)
st.title("Batarya ve Isıtıcı Arıza Teşhisi")
st.caption("Elektrikli araç (TUM BMW i3, kış sürüşleri) · model her 5 saniyede son 30 saniyeye bakar")
ust = st.empty()
sol, sag = st.columns([3, 1])
grafik, oran = sol.empty(), sag.empty()
alt_bilgi = st.empty()


def ciz(i):
    simdi = dakika[i]
    goster_gercek = gercegi_goster or i == len(p) - 1
    alarm_verildi = alarm_i is not None and i >= alarm_i

    with ust.container():
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sürüş zamanı", f"{int(simdi)}:{int(simdi % 1 * 60):02d}")
        c2.metric(f"Bu pencerede model (%{guven[i] * 100:.0f} olasılıkla)", TIP[tahmin[i]])
        c3.metric("Art arda arıza penceresi", f"{min(ardisik[i], N)} / {N}")
        c4.metric("Gerçek durum", (TIP[sec["ariza_tipi"]] if simdi >= (baslangic_dk or np.inf) else "Sağlam")
                  if goster_gercek else "gizli")
        if alarm_verildi:
            kac = int((tahmin[alarm_i - N + 1:alarm_i + 1] == teshis).sum())
            metin, sinif = (f"🚨 ALARM — {TIP[teshis]} ({dakika[alarm_i]:.1f}. dakikada verildi · "
                            f"bu arızayı gösteren pencere: {kac} / {N})", "alarm")
        elif ardisik[i] > 0:
            metin, sinif = f"⚠️ Şüphe: son {ardisik[i]} pencerede arıza görüldü, alarm için {N} gerekiyor", "suphe"
        else:
            metin, sinif = "✅ Normal çalışma", "normal"
        st.markdown(f'<div class="kutu {sinif}">{metin}</div>', unsafe_allow_html=True)

    h = ham[ham["dakika"] <= simdi].melt("dakika", value_vars=[c for c in GOSTER if c in ham], var_name="sinyal",
                                         value_name="deger")
    h["sinyal"] = h["sinyal"].map(GOSTER)
    katmanlar = []
    if goster_gercek and baslangic_dk is not None and simdi >= baslangic_dk:
        katmanlar.append(alt.Chart(pd.DataFrame({"dakika": [baslangic_dk]})).mark_rule(
            color=GRI, strokeDash=[6, 4], strokeWidth=2).encode(x="dakika:Q"))
    if alarm_verildi:
        katmanlar.append(alt.Chart(pd.DataFrame({"dakika": [dakika[alarm_i]]})).mark_rule(
            color=MOR, strokeWidth=2.5).encode(x="dakika:Q"))
    olcek = alt.Scale(domain=[0, float(dakika[-1])])
    paneller = []
    adlar = [g for g in GOSTER.values() if g in set(h["sinyal"])]
    for ad in adlar:
        xi = alt.X("dakika:Q", title=None, scale=olcek)
        cizgi = alt.Chart(h[h["sinyal"] == ad]).mark_line(strokeWidth=1.2, color=YESIL).encode(
            x=xi, y=alt.Y("deger:Q", title=ad, scale=alt.Scale(zero=False)))
        paneller.append(alt.layer(cizgi, *katmanlar).properties(height=110, width=640))

    # modelin her penceredeki kararı: yeşil = sağlam, mor = arıza (grafiklerle aynı zaman ekseninde)
    s = pd.DataFrame({"bas": dakika[:i + 1] - 5 / 60, "son": dakika[:i + 1], "y0": 0, "y1": 1,
                      "karar": ["sağlam" if t == "saglam" else "arıza" for t in tahmin[:i + 1]],
                      "tahmin": [TIP[t] for t in tahmin[:i + 1]]})
    paneller.append(alt.Chart(s).mark_rect().encode(
        x=alt.X("bas:Q", title="dakika   (şerit: modelin her 5 saniyedeki kararı — yeşil sağlam, mor arıza)",
                scale=olcek),
        x2="son:Q", y=alt.Y("y0:Q", title="Model", axis=alt.Axis(labels=False, ticks=False, grid=False),
                            scale=alt.Scale(domain=[0, 1])), y2="y1:Q",
        color=alt.Color("karar:N", scale=alt.Scale(domain=["sağlam", "arıza"], range=[YESIL, MOR]), legend=None),
        tooltip=["tahmin"]).properties(height=28, width=640))
    grafik.altair_chart(alt.vconcat(*paneller), use_container_width=False)

    # her arıza tipi için modelin verdiği oran (bu pencere): yüzde kaç sağlam, yüzde kaç sürüklenme, ...
    o = pd.DataFrame({"tip": [TIP[c] for c in siniflar], "yuzde": olasilik[i] * 100,
                      "renk": ["sağlam" if c == "saglam" else "arıza" for c in siniflar]})
    o["etiket"] = o["yuzde"].map(lambda v: f"%{v:.0f}" if v >= 0.5 else "<%1")
    taban = alt.Chart(o).encode(y=alt.Y("tip:N", title=None, sort="-x"),
                                x=alt.X("yuzde:Q", title="olasılık (%)", scale=alt.Scale(domain=[0, 115])))
    cubuk = taban.mark_bar().encode(color=alt.Color("renk:N", scale=alt.Scale(domain=["sağlam", "arıza"],
                                                                                range=[YESIL, MOR]), legend=None))
    yazi = taban.mark_text(align="left", dx=4, color="#e8e8e8").encode(text="etiket:N")
    with oran.container():
        st.markdown("**Model bu pencerede ne diyor?**")
        st.altair_chart((cubuk + yazi).properties(height=300, width=260), use_container_width=False)
        st.caption("Son 30 saniyeye bakarak her durum için verdiği olasılık. Toplamı %100.")


def ozet():
    with alt_bilgi.container():
        st.subheader("Sonuç")
        if not ariza_var:
            st.write("Sağlam sürüş: " + ("**yanlış alarm verilmedi** ✅" if alarm_i is None else
                                         f"**yanlış alarm** ({dakika[alarm_i]:.1f}. dakika, {TIP[teshis]}) ❌"))
        elif alarm_i is None:
            st.write(f"Arıza (**{TIP[sec['ariza_tipi']]}**) **yakalanamadı** ❌")
        else:
            gecikme = (dakika[alarm_i] - baslangic_dk) * 60
            dogru = "doğru ✅" if teshis == sec["ariza_tipi"] else f"yanlış ❌ (gerçek: {TIP[sec['ariza_tipi']]})"
            if gecikme < 0:
                st.write(f"Alarm arıza başlamadan {-gecikme:.0f} s önce verildi (yanlış alarm) ❌")
            else:
                st.write(f"Arıza **{gecikme:.0f} saniyede** yakalandı; teşhis: **{TIP[teshis]}** — {dogru}")


if oynat:
    for i in range(len(p)):
        ciz(i)
        time.sleep(bekle)
    ozet()
elif sona:
    ciz(len(p) - 1)
    ozet()
else:
    ciz(0)
    alt_bilgi.info("Soldan bir test sürüşü ve arıza seç, sonra ▶ Oynat'a bas.")
