"""
sorus_pm_lib.py — SORUS Teknoloji için ortak öznitelik mühendisliği ve
tahmin mantığı. Hem streamlit_app.py hem de tutarlılık testleri bu
modülü kullanır.
"""

import pandas as pd
import numpy as np
import joblib

DATA_DIR = "data"

FEATURE_ORDER = [
    "sicaklik_c", "nem_yuzde", "kullanim_suresi_saat", "guc_tuketimi_w",
    "titresim_mm_s", "hata_sayisi", "cihaz_yasi_ay", "cihaz_tipi_enc",
    "yas_grubu_enc", "sicaklik_kategori_enc", "ay", "hafta_gunu",
    "guc_sapma_orani", "titresim_esik_asimi", "hata_yogunlugu",
    "yas_basi_hata", "yogun_kullanim", "yasli_ve_titresimli",
    "sicak_ve_yogun_kullanim", "hata_ve_sapma", "bakim_risk_skoru",
]


def load_artifacts(data_dir=DATA_DIR, model_name="CatBoost"):
    models = joblib.load(f"{data_dir}/fitted_models.joblib")
    preprocessor = joblib.load(f"{data_dir}/preprocessor_fitted.joblib")
    df_ref = pd.read_csv(f"{data_dir}/sorus_iot_features.csv")
    return models[model_name], preprocessor, df_ref


def normalize_single(value, ref_series):
    lo, hi = ref_series.min(), ref_series.max()
    return float(np.clip((value - lo) / (hi - lo + 1e-9), 0, 1))


def engineer_features(df_ref, tipi_enc_map, guc_medyan_map,
                       cihaz_tipi, cihaz_yasi_ay, sicaklik_c, nem_yuzde,
                       kullanim_suresi_saat, guc_tuketimi_w, titresim_mm_s,
                       hata_sayisi, ay=6, hafta_gunu=2):
    """feature_engineering.py ile birebir aynı mantık - tek bir kayıt için."""
    cihaz_tipi_enc = tipi_enc_map.get(cihaz_tipi, 0)

    if cihaz_yasi_ay <= 6:
        yas_grubu_enc = 0
    elif cihaz_yasi_ay <= 12:
        yas_grubu_enc = 1
    elif cihaz_yasi_ay <= 24:
        yas_grubu_enc = 2
    elif cihaz_yasi_ay <= 48:
        yas_grubu_enc = 3
    else:
        yas_grubu_enc = 4

    if sicaklik_c <= 55:
        sicaklik_kategori_enc = 0
        sicaklik_kategori = "Normal"
    elif sicaklik_c <= 75:
        sicaklik_kategori_enc = 1
        sicaklik_kategori = "Yuksek"
    else:
        sicaklik_kategori_enc = 2
        sicaklik_kategori = "Kritik"

    guc_medyan = guc_medyan_map.get(cihaz_tipi, guc_tuketimi_w)
    guc_sapma_orani = abs(guc_tuketimi_w - guc_medyan) / guc_medyan

    titresim_esik_asimi = int(titresim_mm_s > 3.5)
    hata_yogunlugu = hata_sayisi / (kullanim_suresi_saat + 1)
    yas_basi_hata = hata_sayisi / (cihaz_yasi_ay + 1)
    yogun_kullanim = int(kullanim_suresi_saat > 20)

    yasli_ve_titresimli = int(cihaz_yasi_ay > 36 and titresim_esik_asimi == 1)
    sicak_ve_yogun_kullanim = int(sicaklik_kategori == "Kritik" and yogun_kullanim == 1)
    hata_ve_sapma = int(hata_sayisi >= 2 and guc_sapma_orani > 0.15)

    raw_score = (
        normalize_single(titresim_mm_s, df_ref["titresim_mm_s"]) * 3
        + normalize_single(hata_yogunlugu, df_ref["hata_yogunlugu"]) * 3
        + normalize_single(guc_sapma_orani, df_ref["guc_sapma_orani"]) * 2
        + normalize_single(cihaz_yasi_ay, df_ref["cihaz_yasi_ay"]) * 2
        + yasli_ve_titresimli * 2
        + hata_ve_sapma * 2
        + sicak_ve_yogun_kullanim * 1
        + normalize_single(sicaklik_c, df_ref["sicaklik_c"]) * 1
    )
    bakim_risk_skoru = normalize_single(raw_score, df_ref["bakim_risk_skoru"] * 16)

    row = {
        "sicaklik_c": sicaklik_c, "nem_yuzde": nem_yuzde,
        "kullanim_suresi_saat": kullanim_suresi_saat, "guc_tuketimi_w": guc_tuketimi_w,
        "titresim_mm_s": titresim_mm_s, "hata_sayisi": hata_sayisi,
        "cihaz_yasi_ay": cihaz_yasi_ay, "cihaz_tipi_enc": cihaz_tipi_enc,
        "yas_grubu_enc": yas_grubu_enc, "sicaklik_kategori_enc": sicaklik_kategori_enc,
        "ay": ay, "hafta_gunu": hafta_gunu, "guc_sapma_orani": guc_sapma_orani,
        "titresim_esik_asimi": titresim_esik_asimi, "hata_yogunlugu": hata_yogunlugu,
        "yas_basi_hata": yas_basi_hata, "yogun_kullanim": yogun_kullanim,
        "yasli_ve_titresimli": yasli_ve_titresimli,
        "sicak_ve_yogun_kullanim": sicak_ve_yogun_kullanim,
        "hata_ve_sapma": hata_ve_sapma, "bakim_risk_skoru": bakim_risk_skoru,
    }
    return pd.DataFrame([row])[FEATURE_ORDER]


def predict_risk(model, preprocessor, feat_df):
    X_p = preprocessor.transform(feat_df)
    proba = model.predict_proba(X_p)[0, 1]
    return proba
