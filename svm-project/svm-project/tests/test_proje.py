"""Birim testleri:  pytest"""
import json

import numpy as np
import pandas as pd
import pytest

from src import config
from src.svm_scratch import LinearSVMScratch
from src.veri_isleme import (encode, fill_missing, fit_scaler, load_processed, load_raw, make_target,
                             scale_with_meta, scaled_arrays, split)


@pytest.fixture(scope="module")
def df():
    return make_target(fill_missing(load_raw()))


def test_ham_veri_boyutu():
    raw = load_raw()
    assert raw.shape == (649, 33)
    assert {"absences", "G1", "G2", "G3"} <= set(raw.columns)


def test_eksik_deger_yok(df):
    assert df.isna().sum().sum() == 0


def test_hedef_degisken_dogru(df):
    assert set(df[config.TARGET].unique()) == {0, 1}
    assert ((df["G3"] < config.PASS_THRESHOLD).astype(int) == df[config.TARGET]).all()


def test_g3_ozelliklerde_yok(df):
    """G3 hedefi belirlediği için özelliklerde olmamalı (veri sızıntısı)."""
    X, y = encode(df)
    assert "G3" not in X.columns and config.TARGET not in X.columns
    assert X.shape[0] == len(y)


def test_kodlama_sayisal(df):
    X, _ = encode(df)
    assert all(np.issubdtype(t, np.number) for t in X.dtypes)


def test_ayrim_oranlari_korunuyor(df):
    X, y = encode(df)
    X_tr, X_te, y_tr, y_te = split(X, y)
    assert len(X_te) == pytest.approx(0.2 * len(X), abs=1)
    assert y_tr.mean() == pytest.approx(y_te.mean(), abs=0.02)


def test_olceklendirici_sadece_egitime_fit_edilir(df):
    X, y = encode(df)
    X_tr, X_te, _, _ = split(X, y)
    sc = fit_scaler(X_tr)
    assert np.allclose(sc.transform(X_tr).mean(axis=0), 0, atol=1e-8)
    # test verisinin ortalaması tam 0 OLMAZ (test bilgisi ölçekleyiciye sızmadı)
    assert not np.allclose(sc.transform(X_te).mean(axis=0), 0, atol=1e-8)


def test_kayitli_olcekleme_sklearn_ile_ayni(df):
    train, test, meta = load_processed()
    X_tr = train[meta["feature_names"]]
    sc = fit_scaler(X_tr)
    assert np.allclose(scale_with_meta(X_tr, meta), sc.transform(X_tr))


def test_islenmis_veri_boyutlari():
    train, test, meta = load_processed()
    Xtr, ytr, Xte, yte = scaled_arrays(train, test, meta)
    assert Xtr.shape == (meta["n_train"], len(meta["feature_names"]))
    assert Xte.shape[0] == meta["n_test"] == len(yte)


def test_sifirdan_svm_ayrilabilir_veride_ogrenir():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, .5, (50, 2)), rng.normal(2, .5, (50, 2))])
    y = np.r_[np.zeros(50), np.ones(50)]
    m = LinearSVMScratch(lr=0.1, C=1.0, epochs=300).fit(X, y)
    assert (m.predict(X) == y).mean() > 0.97


def test_model_dosyalari_ve_sonuclar_var():
    assert (config.MODEL_DIR / "svm_sklearn.joblib").exists()
    info = json.loads((config.MODEL_DIR / "svm_model.json").read_text(encoding="utf-8"))
    assert info["en_iyi_parametreler"]["kernel"] in ("linear", "rbf")
    sonuc = pd.read_csv(config.REPORTS / "sonuclar.csv")
    assert {"Accuracy", "Precision", "Recall", "F1"} <= set(sonuc.columns)


def test_riskli_ogrenci_recall_yuksek():
    """Erken uyarı için en önemli koşul: riskli öğrencilerin çoğu yakalanmalı."""
    sonuc = pd.read_csv(config.REPORTS / "sonuclar.csv")
    sk = sonuc[sonuc["Model"].str.contains("sklearn") & sonuc["Model"].str.contains("en iyi")].iloc[0]
    assert sk["Recall"] >= 0.8
