"""
SORUS Teknoloji - Yapay Zeka Tabanlı Arıza Tahmin Sistemi
Profesyonel Streamlit Dashboard

Çalıştırmak için:
    pip install streamlit pandas numpy scikit-learn catboost xgboost joblib plotly
    streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

import sorus_pm_lib as pm

# ─────────────────────────────────────────────────────────────────────────
# SAYFA AYARLARI & TEMA
# ─────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SORUS | Arıza Tahmin Sistemi",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ALARM_ESIK = 80
IZLEME_ESIK = 40

NAVY = "#0B1F3A"
NAVY_2 = "#132A4E"
ACCENT = "#2E7BE0"
ACCENT_2 = "#5FA8FF"
OK_GREEN = "#1FA774"
WARN_AMBER = "#E0A82E"
BAD_RED = "#D64545"
BG = "#F4F6FA"
CARD = "#FFFFFF"
TEXT_MUTED = "#5B6B82"

CIHAZ_TIPI_IKON = {
    "OXİ Akıllı Elektronik Dezenfektan": "🧴",
    "Endüstriyel IoT Kontrol Kartı": "🔌",
    "Uzaktan Yönetim Modülü": "📡",
    "Akıllı Sensör Ünitesi": "📟",
}

st.markdown(f"""
<style>
    .stApp {{ background-color: {BG}; }}
    #MainMenu, footer {{ visibility: hidden; }}

    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {NAVY} 0%, {NAVY_2} 100%);
    }}
    section[data-testid="stSidebar"] * {{ color: #E7ECF5 !important; }}
    section[data-testid="stSidebar"] .stRadio label {{ font-size: 0.95rem; }}

    .sorus-header {{
        background: linear-gradient(120deg, {NAVY} 0%, {ACCENT} 140%);
        padding: 1.6rem 2rem; border-radius: 14px; margin-bottom: 1.4rem;
        box-shadow: 0 8px 24px rgba(11,31,58,0.18);
    }}
    .sorus-header h1 {{ color: white; margin: 0; font-size: 1.6rem; font-weight: 700; }}
    .sorus-header p {{ color: #CFE0FF; margin: 0.3rem 0 0 0; font-size: 0.92rem; }}

    div[data-testid="stMetric"] {{
        background: {CARD}; border-radius: 12px; padding: 1rem 1.1rem;
        box-shadow: 0 2px 10px rgba(11,31,58,0.06); border: 1px solid #E6EAF2;
    }}
    div[data-testid="stMetric"] label {{ color: {TEXT_MUTED} !important; font-weight: 600; }}

    .sorus-card {{
        background: {CARD}; border-radius: 12px; padding: 1.2rem 1.4rem;
        box-shadow: 0 2px 10px rgba(11,31,58,0.06); border: 1px solid #E6EAF2;
        margin-bottom: 1rem;
    }}
    .sorus-section-title {{
        font-size: 1.05rem; font-weight: 700; color: {NAVY}; margin-bottom: 0.6rem;
    }}
    .badge {{ padding: 0.25rem 0.7rem; border-radius: 999px; font-weight: 700; font-size: 0.8rem; }}
    .badge-red {{ background: #FCE4E4; color: {BAD_RED}; }}
    .badge-amber {{ background: #FBF0DA; color: #8A6412; }}
    .badge-green {{ background: #DFF5EC; color: {OK_GREEN}; }}

    div[data-testid="stDataFrame"] {{ border-radius: 10px; overflow: hidden; }}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────
# VERİ / MODEL YÜKLEME
# ─────────────────────────────────────────────────────────────────────────
@st.cache_resource
def _load():
    return pm.load_artifacts(model_name="CatBoost")


model, preprocessor, df_ref = _load()
tipi_enc_map = dict(zip(df_ref["cihaz_tipi"], df_ref["cihaz_tipi_enc"]))
guc_medyan_map = df_ref.groupby("cihaz_tipi")["guc_tuketimi_w"].median().to_dict()


@st.cache_data
def _skorla_filo(_df_ref, n=250, seed=7):
    sample = _df_ref.sample(n, random_state=seed).copy()
    X = sample[pm.FEATURE_ORDER]
    Xp = preprocessor.transform(X)
    sample["risk_%"] = (model.predict_proba(Xp)[:, 1] * 100).round(1)
    sample["durum"] = np.select(
        [sample["risk_%"] >= ALARM_ESIK, sample["risk_%"] >= IZLEME_ESIK],
        ["ALARM", "İZLE"], default="NORMAL",
    )
    return sample


filo = _skorla_filo(df_ref)


@st.cache_data
def _oznitelik_onem():
    try:
        imp = model.get_feature_importance()
    except AttributeError:
        imp = model.feature_importances_
    return pd.DataFrame({"öznitelik": pm.FEATURE_ORDER, "önem": imp}) \
        .sort_values("önem", ascending=True)


# ─────────────────────────────────────────────────────────────────────────
# ORTAK YARDIMCI FONKSİYONLAR
# ─────────────────────────────────────────────────────────────────────────
def durum_rengi(risk):
    if risk >= ALARM_ESIK:
        return BAD_RED, "ALARM"
    if risk >= IZLEME_ESIK:
        return WARN_AMBER, "İZLE"
    return OK_GREEN, "NORMAL"


def render_gauge(risk, key=None, height=300):
    color, _ = durum_rengi(risk)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk,
        number={"suffix": "%", "font": {"size": 40, "color": NAVY}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": TEXT_MUTED},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, IZLEME_ESIK], "color": "#EAF3EC"},
                {"range": [IZLEME_ESIK, ALARM_ESIK], "color": "#FBF0DA"},
                {"range": [ALARM_ESIK, 100], "color": "#FBE1E1"},
            ],
            "threshold": {"line": {"color": BAD_RED, "width": 4}, "thickness": 0.85, "value": ALARM_ESIK},
        },
    ))
    fig.update_layout(height=height, margin=dict(t=20, b=10, l=25, r=25),
                       paper_bgcolor="rgba(0,0,0,0)", font={"family": "sans-serif"})
    st.plotly_chart(fig, use_container_width=True, key=key)


def render_alarm_badge(risk, label):
    color, durum = durum_rengi(risk)
    cls = {"ALARM": "badge-red", "İZLE": "badge-amber", "NORMAL": "badge-green"}[durum]
    ikon = {"ALARM": "🚨", "İZLE": "⚠️", "NORMAL": "✅"}[durum]
    st.markdown(
        f'<span class="badge {cls}">{ikon} {durum}</span> '
        f'<span style="color:{TEXT_MUTED}; margin-left:0.4rem;">{label} — risk %{risk:.1f}</span>',
        unsafe_allow_html=True,
    )
    if durum == "ALARM":
        st.error(f"**{label}** için arıza riski eşik değeri %{ALARM_ESIK}'i aştı — saha teknisyeni yönlendirilmeli.")
    elif durum == "İZLE":
        st.warning(f"**{label}** orta risk seviyesinde — yakın takip önerilir.")
    else:
        st.success(f"**{label}** normal aralıkta çalışıyor.")


def plotly_theme(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "sans-serif", "color": NAVY},
        margin=dict(t=40, b=20, l=10, r=10),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────
# SIDEBAR — NAVİGASYON
# ─────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛠️ SORUS Teknoloji")
    st.caption("Arıza Tahmin Sistemi · CatBoost")
    st.markdown("---")
    sayfa = st.radio(
        "Sayfa",
        ["📊 Genel Bakış", "📟 Tekil Cihaz Analizi", "🗂️ Filo Yönetimi", "🧠 Model Performansı"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption(f"Alarm eşiği: **%{ALARM_ESIK}**")
    st.caption(f"İzleme eşiği: **%{IZLEME_ESIK}**")
    st.caption("Veri: SORUS IoT filo kayıtları (örneklem)")

st.markdown(f"""
<div class="sorus-header">
    <h1>Yapay Zeka Tabanlı Arıza Tahmin Sistemi</h1>
    <p>OXİ Akıllı Elektronik Dezenfektan · Endüstriyel IoT Kontrol Kartı · Uzaktan Yönetim Modülü · Akıllı Sensör Ünitesi</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────
# SAYFA 1 — GENEL BAKIŞ
# ─────────────────────────────────────────────────────────────────────────
if sayfa == "📊 Genel Bakış":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("İzlenen Cihaz", len(filo))
    c2.metric("🚨 Alarmda", int((filo["durum"] == "ALARM").sum()))
    c3.metric("⚠️ İzlemede", int((filo["durum"] == "İZLE").sum()))
    c4.metric("Ortalama Risk", f"%{filo['risk_%'].mean():.1f}")

    col_a, col_b = st.columns([1.3, 1])
    with col_a:
        st.markdown('<div class="sorus-card">', unsafe_allow_html=True)
        st.markdown('<div class="sorus-section-title">Risk Skoru Dağılımı</div>', unsafe_allow_html=True)
        fig = px.histogram(filo, x="risk_%", nbins=25, color_discrete_sequence=[ACCENT])
        fig.add_vline(x=ALARM_ESIK, line_dash="dash", line_color=BAD_RED,
                       annotation_text="Alarm eşiği", annotation_position="top")
        fig.update_layout(xaxis_title="Risk (%)", yaxis_title="Cihaz sayısı", showlegend=False)
        st.plotly_chart(plotly_theme(fig), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_b:
        st.markdown('<div class="sorus-card">', unsafe_allow_html=True)
        st.markdown('<div class="sorus-section-title">Cihaz Tipine Göre Ortalama Risk</div>', unsafe_allow_html=True)
        tip_ort = filo.groupby("cihaz_tipi")["risk_%"].mean().sort_values().reset_index()
        fig2 = px.bar(tip_ort, x="risk_%", y="cihaz_tipi", orientation="h",
                       color="risk_%", color_continuous_scale=["#1FA774", "#E0A82E", "#D64545"])
        fig2.update_layout(xaxis_title="Ortalama risk (%)", yaxis_title="", coloraxis_showscale=False)
        st.plotly_chart(plotly_theme(fig2), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sorus-card">', unsafe_allow_html=True)
    st.markdown('<div class="sorus-section-title">🚨 Öncelikli Aksiyon Listesi (En Yüksek Riskli 8 Cihaz)</div>', unsafe_allow_html=True)
    top8 = filo.sort_values("risk_%", ascending=False).head(8)
    st.dataframe(
        top8[["cihaz_id", "cihaz_tipi", "cihaz_yasi_ay", "sicaklik_c", "titresim_mm_s",
              "hata_sayisi", "risk_%", "durum"]],
        use_container_width=True, hide_index=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────
# SAYFA 2 — TEKİL CİHAZ ANALİZİ
# ─────────────────────────────────────────────────────────────────────────
elif sayfa == "📟 Tekil Cihaz Analizi":
    col_in, col_out = st.columns([1, 1.4])

    with col_in:
        st.markdown('<div class="sorus-card">', unsafe_allow_html=True)
        st.markdown('<div class="sorus-section-title">Sensör Verisi</div>', unsafe_allow_html=True)
        cihaz_tipi = st.selectbox("Cihaz Tipi", sorted(tipi_enc_map.keys()),
                                   format_func=lambda t: f"{CIHAZ_TIPI_IKON.get(t, '📦')} {t}")
        cihaz_yasi_ay = st.slider("Cihaz Yaşı (ay)", 1, 96, 12)
        sicaklik_c = st.slider("Sıcaklık (°C)", 20.0, 95.0, 42.0)
        nem_yuzde = st.slider("Nem (%)", 5.0, 95.0, 45.0)
        kullanim_suresi_saat = st.slider("Günlük Çalışma Süresi (saat)", 0.5, 24.0, 16.0)
        guc_tuketimi_w = st.slider("Güç Tüketimi (W)", 0.5, 25.0, float(guc_medyan_map.get(cihaz_tipi, 5.0)))
        titresim_mm_s = st.slider("Titreşim (mm/s)", 0.05, 18.0, 1.5)
        hata_sayisi = st.slider("Son 30 Gündeki Hata Logu Sayısı", 0, 20, 0)
        st.markdown('</div>', unsafe_allow_html=True)

    feat_df = pm.engineer_features(
        df_ref, tipi_enc_map, guc_medyan_map,
        cihaz_tipi, cihaz_yasi_ay, sicaklik_c, nem_yuzde,
        kullanim_suresi_saat, guc_tuketimi_w, titresim_mm_s, hata_sayisi,
    )
    risk = pm.predict_risk(model, preprocessor, feat_df) * 100

    with col_out:
        st.markdown('<div class="sorus-card">', unsafe_allow_html=True)
        st.markdown('<div class="sorus-section-title">Anlık Risk Skoru</div>', unsafe_allow_html=True)
        render_gauge(risk, key="gauge_manual", height=290)
        render_alarm_badge(risk, cihaz_tipi)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="sorus-card">', unsafe_allow_html=True)
        st.markdown('<div class="sorus-section-title">Girilen Değerlerin Filo Ortalamasıyla Karşılaştırması</div>', unsafe_allow_html=True)
        karsilastirma = pd.DataFrame({
            "öznitelik": ["Sıcaklık (°C)", "Nem (%)", "Çalışma Süresi (saat)",
                          "Güç Tüketimi (W)", "Titreşim (mm/s)", "Hata Sayısı", "Cihaz Yaşı (ay)"],
            "bu cihaz": [sicaklik_c, nem_yuzde, kullanim_suresi_saat, guc_tuketimi_w,
                         titresim_mm_s, hata_sayisi, cihaz_yasi_ay],
            "filo ortalaması": [
                df_ref["sicaklik_c"].mean(), df_ref["nem_yuzde"].mean(),
                df_ref["kullanim_suresi_saat"].mean(), df_ref["guc_tuketimi_w"].mean(),
                df_ref["titresim_mm_s"].mean(), df_ref["hata_sayisi"].mean(),
                df_ref["cihaz_yasi_ay"].mean(),
            ],
        })
        fig3 = go.Figure()
        fig3.add_bar(y=karsilastirma["öznitelik"], x=karsilastirma["bu cihaz"],
                     name="Bu cihaz", orientation="h", marker_color=ACCENT)
        fig3.add_bar(y=karsilastirma["öznitelik"], x=karsilastirma["filo ortalaması"],
                     name="Filo ortalaması", orientation="h", marker_color="#C7D3E5")
        fig3.update_layout(barmode="group", height=320, legend=dict(orientation="h", y=1.12))
        st.plotly_chart(plotly_theme(fig3), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        with st.expander("Hesaplanan öznitelik mühendisliği çıktısı"):
            st.dataframe(feat_df.T.rename(columns={0: "Değer"}))


# ─────────────────────────────────────────────────────────────────────────
# SAYFA 3 — FİLO YÖNETİMİ
# ─────────────────────────────────────────────────────────────────────────
elif sayfa == "🗂️ Filo Yönetimi":
    st.markdown('<div class="sorus-card">', unsafe_allow_html=True)
    st.markdown('<div class="sorus-section-title">Filtreler</div>', unsafe_allow_html=True)
    fc1, fc2 = st.columns([1.4, 1])
    with fc1:
        secili_tipler = st.multiselect("Cihaz Tipi", sorted(filo["cihaz_tipi"].unique()),
                                        default=sorted(filo["cihaz_tipi"].unique()))
    with fc2:
        secili_durum = st.multiselect("Durum", ["ALARM", "İZLE", "NORMAL"],
                                       default=["ALARM", "İZLE", "NORMAL"])
    st.markdown('</div>', unsafe_allow_html=True)

    goruntulenen = filo[filo["cihaz_tipi"].isin(secili_tipler) & filo["durum"].isin(secili_durum)]

    c1, c2, c3 = st.columns(3)
    c1.metric("Gösterilen Cihaz", len(goruntulenen))
    c2.metric("Alarmda", int((goruntulenen["durum"] == "ALARM").sum()))
    c3.metric("Ortalama Risk", f"%{goruntulenen['risk_%'].mean():.1f}" if len(goruntulenen) else "—")

    col_t, col_p = st.columns([1.6, 1])
    with col_t:
        st.markdown('<div class="sorus-card">', unsafe_allow_html=True)
        st.markdown('<div class="sorus-section-title">Cihaz Listesi</div>', unsafe_allow_html=True)
        st.dataframe(
            goruntulenen[["cihaz_id", "cihaz_tipi", "cihaz_yasi_ay", "sicaklik_c", "nem_yuzde",
                          "kullanim_suresi_saat", "guc_tuketimi_w", "titresim_mm_s",
                          "hata_sayisi", "risk_%", "durum"]]
            .sort_values("risk_%", ascending=False),
            use_container_width=True, hide_index=True, height=420,
        )
        st.markdown('</div>', unsafe_allow_html=True)
    with col_p:
        st.markdown('<div class="sorus-card">', unsafe_allow_html=True)
        st.markdown('<div class="sorus-section-title">Cihaz Tipi Dağılımı</div>', unsafe_allow_html=True)
        fig4 = px.pie(goruntulenen, names="cihaz_tipi", hole=0.55,
                       color_discrete_sequence=[NAVY, ACCENT, ACCENT_2, "#9FC1EE"])
        fig4.update_traces(textposition="inside", textinfo="percent")
        fig4.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(plotly_theme(fig4), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.divider()
    st.markdown('<div class="sorus-card">', unsafe_allow_html=True)
    st.markdown('<div class="sorus-section-title">🔎 Cihaz Bazında Anlık Risk Skoru</div>', unsafe_allow_html=True)
    if len(goruntulenen) == 0:
        st.info("Filtrelere uyan cihaz yok.")
    else:
        secili_id = st.selectbox(
            "Cihaz ID seçin", goruntulenen["cihaz_id"].tolist(),
            format_func=lambda cid: f"#{cid} — {goruntulenen.loc[goruntulenen['cihaz_id'] == cid, 'cihaz_tipi'].iloc[0]}",
        )
        satir = goruntulenen.loc[goruntulenen["cihaz_id"] == secili_id].iloc[0]

        col_bilgi, col_gauge = st.columns([1, 1.3])
        with col_bilgi:
            st.markdown(f"**Cihaz Tipi:** {CIHAZ_TIPI_IKON.get(satir['cihaz_tipi'], '📦')} {satir['cihaz_tipi']}")
            st.markdown(f"**Cihaz Yaşı:** {int(satir['cihaz_yasi_ay'])} ay")
            st.markdown(f"**Sıcaklık:** {satir['sicaklik_c']:.1f} °C")
            st.markdown(f"**Nem:** {satir['nem_yuzde']:.1f} %")
            st.markdown(f"**Günlük Çalışma Süresi:** {satir['kullanim_suresi_saat']:.1f} saat")
            st.markdown(f"**Güç Tüketimi:** {satir['guc_tuketimi_w']:.2f} W")
            st.markdown(f"**Titreşim:** {satir['titresim_mm_s']:.2f} mm/s")
            st.markdown(f"**Son 30 Gün Hata Sayısı:** {int(satir['hata_sayisi'])}")
        with col_gauge:
            render_gauge(float(satir["risk_%"]), key=f"gauge_fleet_{secili_id}", height=280)
            render_alarm_badge(float(satir["risk_%"]), f"Cihaz #{secili_id}")
    st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────
# SAYFA 4 — MODEL PERFORMANSI
# ─────────────────────────────────────────────────────────────────────────
else:
    c1, c2, c3 = st.columns(3)
    c1.metric("Kullanılan Model", "CatBoost")
    c2.metric("Öznitelik Sayısı", len(pm.FEATURE_ORDER))
    c3.metric("Referans Kayıt Sayısı", f"{len(df_ref):,}".replace(",", "."))

    st.markdown('<div class="sorus-card">', unsafe_allow_html=True)
    st.markdown('<div class="sorus-section-title">Öznitelik Önem Düzeyleri</div>', unsafe_allow_html=True)
    imp_df = _oznitelik_onem().tail(15)
    fig5 = px.bar(imp_df, x="önem", y="öznitelik", orientation="h", color_discrete_sequence=[ACCENT])
    fig5.update_layout(height=480, xaxis_title="Önem skoru", yaxis_title="")
    st.plotly_chart(plotly_theme(fig5), use_container_width=True)
    st.caption("Model, öznitelik mühendisliği ile üretilen `bakim_risk_skoru`, `titresim_mm_s`, `hata_yogunlugu` gibi türetilmiş "
               "değişkenlere ham sensör verilerinden daha fazla ağırlık veriyor.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sorus-card">', unsafe_allow_html=True)
    st.markdown('<div class="sorus-section-title">Kullanılan Tüm Özellikler</div>', unsafe_allow_html=True)
    oz1, oz2 = st.columns(2)
    with oz1:
        st.markdown("**Ham sensör öznitelikleri**")
        st.markdown("""
- Sıcaklık (°C)
- Nem (%)
- Günlük çalışma süresi (saat)
- Güç tüketimi (W)
- Titreşim (mm/s)
- Hata sayısı (son 30 gün)
- Cihaz yaşı (ay)
- Cihaz tipi
        """)
    with oz2:
        st.markdown("**Türetilmiş (feature engineering) öznitelikler**")
        st.markdown("""
- Yaş grubu, sıcaklık kategorisi
- Güç sapma oranı, titreşim eşik aşımı
- Hata yoğunluğu, yaş başı hata
- Yoğun kullanım, yaşlı+titreşimli, sıcak+yoğun kullanım, hata+sapma bayrakları
- Bileşik **bakım risk skoru**
        """)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown(
    f'<p style="text-align:center; color:{TEXT_MUTED}; font-size:0.8rem; margin-top:1.5rem;">'
    'SORUS Teknoloji — Staj Projesi Demo Sistemi. Gerçek üretim kararları için kullanılmamalıdır.</p>',
    unsafe_allow_html=True,
)
