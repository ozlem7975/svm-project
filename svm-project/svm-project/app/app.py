"""SVM ile Öğrenci Risk Tahmini — sınıf sunumu için etkileşimli demo.

Proje kök klasöründen çalıştır:
    streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import f1_score, recall_score
from sklearn.svm import SVC

from src import config
from src.veri_isleme import fill_missing, load_processed, load_raw, make_target, scale_with_meta, scaled_arrays

st.set_page_config(page_title="SVM ile Öğrenci Risk Tahmini", page_icon="🎓", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1300px;}
.hero {background: linear-gradient(120deg, #1d3b6e 0%, #16213a 55%, #0e1117 100%);
       border: 1px solid #2a3a5c; border-radius: 18px; padding: 28px 32px; margin-bottom: 18px;}
.hero h1 {margin: 0 0 6px 0; font-size: 2.2rem;}
.hero p {margin: 0; font-size: 1.05rem; color: #c9d3e6;}
.kart {background: #161B26; border: 1px solid #263046; border-radius: 14px; padding: 18px 20px; height: 100%;}
.kart h4 {margin: 0 0 8px 0; font-size: 1.05rem;}
.kart p, .kart li {color: #c4cbd8; font-size: 0.95rem; margin-bottom: 4px;}
.not {background: #13233d; border-left: 4px solid #4F9DFF; border-radius: 8px; padding: 12px 16px; color: #d4dcea;}
.risk {background: #3a1620; border-left: 4px solid #ff5d6c; border-radius: 8px; padding: 14px 18px; color: #ffd9de; font-size: 1.1rem;}
.iyi {background: #12301f; border-left: 4px solid #2fbf71; border-radius: 8px; padding: 14px 18px; color: #d7efe1; font-size: 1.1rem;}
div[data-testid="stMetric"] {background: #161B26; border: 1px solid #263046; border-radius: 12px; padding: 12px 16px;}
</style>
""", unsafe_allow_html=True)

RENK = {0: "#4F9DFF", 1: "#ff5d6c"}
AD = {0: "Normal", 1: "Risk"}
SAYISAL = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime",
           "goout", "Dalc", "Walc", "health", "absences", "G1", "G2"]


def stil(fig, h=400):
    fig.update_layout(template="plotly_dark", height=h, margin=dict(l=10, r=10, t=50, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#161B26", font=dict(size=13))
    fig.update_xaxes(gridcolor="#263046"); fig.update_yaxes(gridcolor="#263046")
    return fig


@st.cache_data
def veri():
    train, test, meta = load_processed()
    df = make_target(fill_missing(load_raw()))
    return train, test, meta, df


@st.cache_resource
def modeller():
    model = joblib.load(config.MODEL_DIR / "svm_sklearn.joblib")
    info = json.loads((config.MODEL_DIR / "svm_model.json").read_text(encoding="utf-8"))
    return model, info


train, test, meta, df = veri()
model, info = modeller()
sonuc = pd.read_csv(config.REPORTS / "sonuclar.csv")
Xtr, ytr, Xte, yte = scaled_arrays(train, test, meta)
FEATS = meta["feature_names"]
BP = info["en_iyi_parametreler"]

st.markdown("""
<div class="hero">
  <h1>🎓 SVM ile Öğrenci Risk Tahmini</h1>
  <p>Destek Vektör Makineleri (SVM) · Kernel Trick · Erken uyarı sistemi<br>
  Veri: <b>UCI Student Performance</b> (649 öğrenci) · Amaç: riskli öğrencileri dönem ortasında fark etmek</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🧭 Nasıl gezinilir?")
    st.markdown(
        "1. **🏠 Proje** sekmesinden problemi ve SVM'i öğren\n"
        "2. **📡 Veri** sekmesinde veriyi tanı\n"
        "3. **🔍 Karar Sınırı** ile Kernel Trick'i canlı dene\n"
        "4. **🎮 Risk Hesaplayıcı** ile bir öğrenciyi değerlendir\n"
        "5. **🏆 Sonuçlar** sekmesinde bulguları gör"
    )
    st.divider()
    st.markdown("### 📋 Proje künyesi")
    st.markdown(
        f"- **Eğitim:** {meta['n_train']} öğrenci (riskli {meta['n_risk_train']})\n"
        f"- **Test:** {meta['n_test']} öğrenci (riskli {meta['n_risk_test']})\n"
        f"- **Özellik sayısı:** {len(FEATS)}\n"
        f"- **Seçilen kernel:** {BP['kernel']}\n"
        f"- **Seçilen C:** {BP['C']:g}\n"
        f"- **Çapraz doğrulama F1:** {info['cv_f1']}"
    )

sek = st.tabs(["🏠 Proje", "📡 Veri", "🔍 Karar Sınırı", "🎮 Risk Hesaplayıcı", "🏆 Sonuçlar"])

# ----------------------------------------------------------------------------
with sek[0]:
    st.subheader("Problem")
    st.markdown(
        "Bir okulda hangi öğrencilerin dersi geçemeyeceğini **final sınavından önce** tahmin edebilirsek, "
        "öğretmen o öğrenciye zamanında destek olabilir. Bu bir **ikili sınıflandırma** problemidir: "
        "öğrenci **risk altında (1)** mı, **normal (0)** mi?"
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="kart"><h4>🎯 Hedef</h4><p>Final notu (G3) 10\'un altındaysa <b>risk = 1</b>.<br>'
                    'G3 özelliklerden çıkarılır, aksi halde cevabı baştan bilirdik (veri sızıntısı).</p></div>',
                    unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="kart"><h4>📊 Özellikler</h4><p>Devamsızlık, 1. ve 2. dönem notları (G1, G2), '
                    'çalışma süresi, geçmiş başarısızlık ve aile/sosyal bilgiler.</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="kart"><h4>⚖️ Dengesiz veri</h4><p>Öğrencilerin yalnızca %15\'i riskli. '
                    'Bu yüzden Accuracy yanıltıcıdır; <b>Recall</b> ve <b>F1</b> öne çıkar.</p></div>',
                    unsafe_allow_html=True)

    st.subheader("SVM nasıl çalışır?")
    st.markdown(
        "SVM, iki sınıfı birbirinden **en geniş boşlukla (marj)** ayıran çizgiyi (yüksek boyutta düzlemi) arar. "
        "Sınırın hemen yanındaki öğrenciler **destek vektörleri**dir; sınırı yalnızca onlar belirler."
    )
    st.latex(r"\min_{w,b}\ \tfrac12\|w\|^2 + C\sum_i \max\!\big(0,\ 1 - y_i(w^\top x_i + b)\big)")
    st.markdown(
        "- **C büyük:** hatalara az tolerans, dar marj, aşırı öğrenme riski\n"
        "- **C küçük:** daha fazla hata toleransı, geniş marj\n"
        "- **Kernel Trick:** veri doğrusal ayrılamıyorsa, noktaları hesaplamadan yüksek boyutlu bir uzaya taşıyıp "
        "orada ayırmayı sağlar. En yaygın kernel **RBF** kullanır:"
    )
    st.latex(r"K(x, x') = \exp\!\big(-\gamma \|x - x'\|^2\big)")
    st.markdown('<div class="not">💡 Bu projede GridSearch <b>linear</b> kernel\'i seçti: '
                'veri (özellikle G1 ve G2) doğrusal olarak iyi ayrılıyor. '
                '<b>🔍 Karar Sınırı</b> sekmesinde bunu kendin deneyebilirsin.</div>', unsafe_allow_html=True)

    st.subheader("Proje akışı")
    a = st.columns(6)
    for col, (n, t) in zip(a, [(1, "Veri"), (2, "EDA"), (3, "Ön işleme"), (4, "Ayrım + ölçekleme"),
                              (5, "SVM eğitimi"), (6, "Değerlendirme")]):
        col.metric(f"Adım {n}", t)

    with st.expander("📖 Sözlük"):
        st.markdown(
            "- **Recall (duyarlılık):** Gerçekten riskli olanların kaçını yakaladık?\n"
            "- **Precision (kesinlik):** 'Riskli' dediklerimizin kaçı gerçekten riskliydi?\n"
            "- **F1:** Precision ve Recall'un dengeli ortalaması\n"
            "- **Confusion Matrix:** Doğru ve yanlış tahminlerin 2×2 tablosu\n"
            "- **Veri sızıntısı:** Test bilgisinin eğitime karışması; sonuçları olduğundan iyi gösterir"
        )

# ----------------------------------------------------------------------------
with sek[1]:
    k = st.columns(4)
    k[0].metric("Öğrenci", f"{len(df)}")
    k[1].metric("Sütun", f"{df.shape[1] - 1}")
    k[2].metric("Riskli öğrenci", f"{int(df['risk'].sum())}")
    k[3].metric("Risk oranı", f"%{df['risk'].mean() * 100:.1f}")

    c1, c2 = st.columns(2)
    with c1:
        sd = df["risk"].map(AD).value_counts().reset_index()
        sd.columns = ["Sınıf", "Öğrenci"]
        f = px.bar(sd, x="Sınıf", y="Öğrenci", color="Sınıf", text="Öğrenci",
                   color_discrete_map={"Normal": RENK[0], "Risk": RENK[1]}, title="Sınıf dağılımı")
        st.plotly_chart(stil(f))
    with c2:
        cols = ["absences", "G1", "G2", "studytime", "failures", "risk"]
        f = px.imshow(df[cols].corr().round(2), text_auto=True, color_continuous_scale="RdBu_r",
                      zmin=-1, zmax=1, title="Korelasyon ısı haritası")
        st.plotly_chart(stil(f))

    st.markdown("##### Bir değişkenin sınıflara göre dağılımı")
    sec = st.selectbox("Değişken", SAYISAL, index=SAYISAL.index("absences"))
    d = df.assign(Sınıf=df["risk"].map(AD))
    f = px.histogram(d, x=sec, color="Sınıf", barmode="overlay", opacity=0.7, nbins=25,
                     color_discrete_map={"Normal": RENK[0], "Risk": RENK[1]})
    st.plotly_chart(stil(f, 340))
    g = df.groupby("risk")[sec].agg(["mean", "median"]).round(2)
    g.index = [AD[i] for i in g.index]
    st.dataframe(g.rename(columns={"mean": "Ortalama", "median": "Medyan"}))

    with st.expander("Ham veriden ilk 10 satır"):
        st.dataframe(df.head(10))

# ----------------------------------------------------------------------------
with sek[2]:
    st.subheader("Karar sınırı laboratuvarı")
    st.markdown("İki özellik seç, kernel ve parametreleri değiştir; SVM'in sınırı nasıl çizdiğini gör. "
                "Arka plan SVM'in tahminidir (kırmızı: risk, mavi: normal), noktalar **test** öğrencileridir.")
    c = st.columns(5)
    f1n = c[0].selectbox("X ekseni", SAYISAL, index=SAYISAL.index("G1"))
    f2n = c[1].selectbox("Y ekseni", SAYISAL, index=SAYISAL.index("G2"))
    kernel = c[2].selectbox("Kernel", ["linear", "rbf"], index=1)
    Cv = c[3].select_slider("C", options=[0.1, 0.3, 1, 3, 10, 30, 100], value=10)
    gam = c[4].select_slider("gamma (yalnızca RBF)", options=[0.01, 0.03, 0.1, 0.3, 1.0], value=0.1)

    if f1n == f2n:
        st.warning("İki farklı özellik seç.")
    else:
        idx = [FEATS.index(f1n), FEATS.index(f2n)]
        mu, sg = np.array(meta["scaler_mean"])[idx], np.array(meta["scaler_scale"])[idx]
        A, B = Xtr[:, idx], Xte[:, idx]
        clf = SVC(kernel=kernel, C=Cv, gamma=gam, class_weight="balanced").fit(A, ytr)
        gx, gy = np.meshgrid(np.linspace(A[:, 0].min() - .3, A[:, 0].max() + .3, 160),
                             np.linspace(A[:, 1].min() - .3, A[:, 1].max() + .3, 160))
        z = clf.decision_function(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
        fig = go.Figure()
        fig.add_trace(go.Contour(x=gx[0] * sg[0] + mu[0], y=gy[:, 0] * sg[1] + mu[1], z=z,
                                 contours=dict(start=-99, end=99, size=99, coloring="fill", showlines=False),
                                 colorscale=[[0, "#3a1620"], [0.5, "#3a1620"], [0.5, "#13233d"], [1, "#13233d"]],
                                 showscale=False, hoverinfo="skip"))
        fig.add_trace(go.Contour(x=gx[0] * sg[0] + mu[0], y=gy[:, 0] * sg[1] + mu[1], z=z,
                                 contours=dict(start=0, end=0, size=1, coloring="none"),
                                 line=dict(color="white", width=2), showscale=False, hoverinfo="skip"))
        rng = np.random.default_rng(0)
        for cl in (0, 1):
            m = yte == cl
            fig.add_trace(go.Scatter(x=B[m, 0] * sg[0] + mu[0] + rng.normal(0, .08, m.sum()),
                                     y=B[m, 1] * sg[1] + mu[1] + rng.normal(0, .08, m.sum()),
                                     mode="markers", name=AD[cl],
                                     marker=dict(color=RENK[cl], size=8, line=dict(color="white", width=.5))))
        fig.update_layout(xaxis_title=f1n, yaxis_title=f2n)
        st.plotly_chart(stil(fig, 520))
        yh = clf.predict(B)
        m1, m2, m3 = st.columns(3)
        m1.metric("Test Recall (risk)", f"{recall_score(yte, yh):.2f}")
        m2.metric("Test F1 (risk)", f"{f1_score(yte, yh):.2f}")
        m3.metric("Destek vektörü sayısı", f"{int(clf.n_support_.sum())}")
        st.markdown('<div class="not">Noktalar üst üste binmesin diye çok küçük bir rastgele kaydırma uygulandı '
                    '(notlar tam sayı olduğu için). Model eğitimde bu kaydırmayı görmez.<br>'
                    '🔎 <b>Dene:</b> RBF + büyük gamma + büyük C seçersen sınır noktaların etrafında kıvrılır '
                    '(aşırı öğrenme); linear kernel ise düz bir çizgi çeker.</div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
with sek[3]:
    st.subheader("Öğrenci risk hesaplayıcı")
    st.markdown("Eğitilmiş modelle (en iyi parametreli sklearn SVM) tek bir öğrenciyi değerlendir. "
                "Burada girmediğin diğer özellikler eğitim verisinin medyanında tutulur. "
                "Bu araç **eğitim amaçlı bir demodur**, gerçek kararlar için kullanılmamalıdır.")
    c = st.columns(5)
    g1 = c[0].slider("G1 (1. dönem notu)", 0, 20, 11)
    g2 = c[1].slider("G2 (2. dönem notu)", 0, 20, 11)
    ab = c[2].slider("Devamsızlık", 0, 30, 4)
    fa = c[3].slider("Daha önce kaldığı ders", 0, 3, 0)
    st_ = c[4].slider("Haftalık çalışma (1-4)", 1, 4, 2)

    taban = train[FEATS].median()
    satir = taban.copy()
    satir["G1"], satir["G2"], satir["absences"], satir["failures"], satir["studytime"] = g1, g2, ab, fa, st_
    x = scale_with_meta(satir.values.reshape(1, -1), meta)
    skor = float(model.decision_function(x)[0])
    risk_mi = skor >= 0

    if risk_mi:
        st.markdown(f'<div class="risk">⚠️ <b>Risk altında</b> — model bu öğrenciyi riskli sınıfa koydu '
                    f'(karar skoru {skor:+.2f}). Öğretmenin ilgilenmesi önerilir.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="iyi">✅ <b>Normal</b> — model bu öğrenciyi risksiz sınıfa koydu '
                    f'(karar skoru {skor:+.2f}).</div>', unsafe_allow_html=True)
    st.caption("Karar skoru 0'dan ne kadar uzaksa model o kadar emindir (SVM'de sınırın işaretli uzaklığı). "
               "Olasılık değildir.")

    # G2 değiştikçe skor nasıl değişiyor?
    xs = np.arange(0, 21)
    skorlar = []
    for v in xs:
        s = satir.copy(); s["G2"] = v
        skorlar.append(float(model.decision_function(scale_with_meta(s.values.reshape(1, -1), meta))[0]))
    f = go.Figure(go.Scatter(x=xs, y=skorlar, mode="lines+markers", line=dict(color="#4F9DFF")))
    f.add_hline(y=0, line_dash="dash", line_color="white", annotation_text="karar sınırı")
    f.add_trace(go.Scatter(x=[g2], y=[skor], mode="markers", marker=dict(size=14, color="#ff5d6c"), name="bu öğrenci"))
    f.update_layout(title="Diğer her şey sabitken G2 notu karar skorunu nasıl değiştirir?",
                    xaxis_title="G2", yaxis_title="Karar skoru (yukarı: normal, aşağı: risk)", showlegend=False)
    st.plotly_chart(stil(f, 360))

# ----------------------------------------------------------------------------
with sek[4]:
    st.subheader("Test seti sonuçları")
    sk = sonuc[sonuc["Model"].str.contains("sklearn") & sonuc["Model"].str.contains("en iyi") &
               ~sonuc["Model"].str.contains("RBF")].iloc[0]
    c = st.columns(4)
    c[0].metric("Accuracy", f"{sk['Accuracy']:.3f}")
    c[1].metric("Precision (risk)", f"{sk['Precision']:.3f}")
    c[2].metric("Recall (risk)", f"{sk['Recall']:.2f}", help="20 riskli öğrencinin 18'i yakalandı")
    c[3].metric("F1 (risk)", f"{sk['F1']:.3f}")

    st.dataframe(sonuc[["Model", "Accuracy", "Precision", "Recall", "F1", "TN", "FP", "FN", "TP"]],
                 hide_index=True)

    for ad in ["model_2_metrik_karsilastirma.png", "model_1_karisiklik_matrisi.png",
               "model_3_kernel_C_karsilastirma.png", "model_4_karar_siniri.png"]:
        st.image(str(config.FIGURES / ad))

    st.subheader("Yorum")
    st.markdown(
        "- **Accuracy yanıltıcıdır.** Hep \"Normal\" diyen baz çizgi bile %84,6 Accuracy alır ama tek riskli öğrenciyi yakalayamaz (Recall = 0).\n"
        "- **Recall = 0,90:** 20 riskli öğrencinin 18'i yakalandı, 2'si kaçırıldı. Erken uyarıda en önemli ölçüt budur.\n"
        "- **Precision = 0,67:** 9 öğrenciye gereksiz alarm verildi. Riskli öğrenciyi kaçırmanın bedeli yanlış alarmdan yüksek olduğu için kabul edilebilir.\n"
        "- **Linear kernel yeterli.** RBF kernel bu veride ek kazanç sağlamadı; ayrım büyük ölçüde G1 ve G2 notlarıyla doğrusal olarak yapılabiliyor.\n"
        "- **Sıfırdan yazılan SVM** aynı Recall'a ulaştı ama daha çok yanlış alarm verdi (Precision 0,46). Ayarsız, basit gradyan inişi kullandığı için beklenen bir fark."
    )
