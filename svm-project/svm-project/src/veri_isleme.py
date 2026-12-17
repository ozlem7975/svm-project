"""Ön işleme hattı: temizleme -> hedef üretimi -> kodlama -> ayrım -> ölçekleme.

Veri sızıntısını önlemek için sıra önemlidir: önce train/test ayrılır,
ölçekleyici SADECE eğitim verisine fit edilir.

Çalıştırma:  python -m src.veri_isleme
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src import config


def load_raw(path=None):
    """Ham UCI dosyasını okur (ayırıcı ';')."""
    return pd.read_csv(path or config.DATA_RAW, sep=";")


def fill_missing(df):
    """Eksik değerleri doldurur: sayısal -> medyan, kategorik -> mod."""
    df = df.copy()
    for col in df.columns:
        if df[col].isna().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
    return df


def make_target(df):
    """G3 < 10 ise risk = 1 (risk altında), değilse 0."""
    df = df.copy()
    df[config.TARGET] = (df["G3"] < config.PASS_THRESHOLD).astype(int)
    return df


def encode(df):
    """One-Hot kodlama. G3 ve hedef özelliklerden çıkarılır (sızıntı önlemi)."""
    X = pd.get_dummies(df.drop(columns=config.LEAK_COLS + [config.TARGET]), drop_first=True).astype(float)
    y = df[config.TARGET].values
    return X, y


def split(X, y):
    """%80 eğitim / %20 test, sınıf oranı korunarak (stratify)."""
    return train_test_split(X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y)


def fit_scaler(X_train):
    """Ölçekleyici yalnızca eğitim verisine fit edilir."""
    return StandardScaler().fit(X_train)


def preprocess():
    """Tüm hattı çalıştırır, ayrılmış (ölçeklenmemiş) veriyi ve ölçekleyiciyi döndürür."""
    df = make_target(fill_missing(load_raw()))
    X, y = encode(df)
    X_train, X_test, y_train, y_test = split(X, y)
    scaler = fit_scaler(X_train)
    return X_train, X_test, y_train, y_test, scaler


def save_processed():
    """data/processed/ altına train.csv, test.csv ve meta.json yazar."""
    X_train, X_test, y_train, y_test, scaler = preprocess()
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{config.TARGET: y_train}).to_csv(config.DATA_PROCESSED / "train.csv", index=False)
    X_test.assign(**{config.TARGET: y_test}).to_csv(config.DATA_PROCESSED / "test.csv", index=False)
    meta = {
        "feature_names": list(X_train.columns),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_risk_train": int(y_train.sum()),
        "n_risk_test": int(y_test.sum()),
        "random_state": config.RANDOM_STATE,
        "pass_threshold": config.PASS_THRESHOLD,
    }
    (config.DATA_PROCESSED / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def load_processed():
    """Kaydedilmiş train/test verisini ve meta bilgisini okur."""
    train = pd.read_csv(config.DATA_PROCESSED / "train.csv")
    test = pd.read_csv(config.DATA_PROCESSED / "test.csv")
    meta = json.loads((config.DATA_PROCESSED / "meta.json").read_text(encoding="utf-8"))
    return train, test, meta


def scale_with_meta(X, meta):
    """Kaydedilmiş eğitim ortalaması/std'si ile ölçekler: z = (x - mean) / scale."""
    return (np.asarray(X, dtype=float) - np.array(meta["scaler_mean"])) / np.array(meta["scaler_scale"])


def scaled_arrays(train, test, meta):
    """(X_train_s, y_train, X_test_s, y_test) döndürür."""
    feats = meta["feature_names"]
    return (scale_with_meta(train[feats], meta), train[config.TARGET].values,
            scale_with_meta(test[feats], meta), test[config.TARGET].values)


if __name__ == "__main__":
    m = save_processed()
    print(f"Eğitim: {m['n_train']} (riskli {m['n_risk_train']}) | Test: {m['n_test']} (riskli {m['n_risk_test']})")
    print(f"Özellik sayısı: {len(m['feature_names'])}")
