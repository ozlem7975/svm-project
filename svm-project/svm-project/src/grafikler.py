"""Rapor grafikleri (reports/figures/ altına kaydedilir)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.svm import SVC

from src import config

sns.set_theme(style="whitegrid")
KOLONLAR = ["absences", "G1", "G2", "studytime", "failures", "risk"]


def _kaydet(fig, ad):
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / ad, dpi=130, bbox_inches="tight")
    return fig


def sinif_dagilimi(df):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(x="risk", data=df, ax=ax, hue="risk", palette=["#4F9DFF", "#ff6b6b"], legend=False)
    ax.set_title("Risk Sınıfı Dağılımı (0: Normal, 1: Risk)")
    for p in ax.patches:
        ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")
    return _kaydet(fig, "eda_01_sinif_dagilimi.png")


def devamsizlik_boxplot(df):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.boxplot(x="risk", y="absences", data=df, ax=ax, hue="risk", palette=["#4F9DFF", "#ff6b6b"], legend=False)
    ax.set_title("Devamsızlık ve Risk")
    return _kaydet(fig, "eda_02_devamsizlik_boxplot.png")


def korelasyon(df):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(df[KOLONLAR].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title("Korelasyon Isı Haritası")
    return _kaydet(fig, "eda_03_korelasyon.png")


def karisiklik_matrisleri(yte, tahminler):
    """tahminler: {başlık: y_pred}"""
    from sklearn.metrics import confusion_matrix
    n = len(tahminler)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4))
    axes = np.atleast_1d(axes)
    for ax, (ad, yh) in zip(axes, tahminler.items()):
        sns.heatmap(confusion_matrix(yte, yh), annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False,
                    xticklabels=["Normal", "Risk"], yticklabels=["Normal", "Risk"])
        ax.set_title(ad, fontsize=10); ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
    fig.tight_layout()
    return _kaydet(fig, "model_1_karisiklik_matrisi.png")


def metrik_karsilastirma(sonuc):
    m = sonuc.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1"])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.barplot(data=m, x="variable", y="value", hue="Model", ax=ax)
    ax.set_xlabel(""); ax.set_ylabel("Değer"); ax.set_ylim(0, 1.05)
    ax.set_title("Model Karşılaştırması (test seti)")
    ax.legend(fontsize=8, loc="lower right")
    return _kaydet(fig, "model_2_metrik_karsilastirma.png")


def kernel_c_karsilastirma(grid_df):
    """GridSearch çapraz doğrulama F1 skorlarını kernel ve C'ye göre çizer (her C için en iyi gamma)."""
    g = grid_df.groupby(["param_kernel", "param_C"], as_index=False)["mean_test_score"].max()
    g["param_C"] = g["param_C"].astype(float)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for k, d in g.groupby("param_kernel"):
        ax.plot(d["param_C"], d["mean_test_score"], marker="o", label=k)
    ax.set_xscale("log"); ax.set_xlabel("C (log ölçek)"); ax.set_ylabel("Çapraz doğrulama F1")
    ax.set_title("Kernel ve C'nin Etkisi (yalnızca eğitim verisi)"); ax.legend()
    return _kaydet(fig, "model_3_kernel_C_karsilastirma.png")


def karar_siniri(Xtr_s, ytr, Xte_s, yte, meta):
    """İki özellik (G1, G2) uzayında linear ve RBF karar sınırı: Kernel Trick'in görsel özeti."""
    idx = [meta["feature_names"].index(f) for f in config.BOUNDARY_FEATURES]
    A, B = Xtr_s[:, idx], Xte_s[:, idx]
    mu, sd = np.array(meta["scaler_mean"])[idx], np.array(meta["scaler_scale"])[idx]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    gx, gy = np.meshgrid(np.linspace(A[:, 0].min() - .3, A[:, 0].max() + .3, 250),
                         np.linspace(A[:, 1].min() - .3, A[:, 1].max() + .3, 250))
    for ax, kernel in zip(axes, ["linear", "rbf"]):
        clf = SVC(kernel=kernel, C=10, gamma="scale", class_weight="balanced").fit(A, ytr)
        z = clf.decision_function(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
        ax.contourf(gx * sd[0] + mu[0], gy * sd[1] + mu[1], z, levels=[-99, 0, 99], colors=["#cfe3ff", "#ffd2d2"], alpha=.8)
        ax.contour(gx * sd[0] + mu[0], gy * sd[1] + mu[1], z, levels=[0], colors="k", linewidths=1.5)
        for c, col, ad in [(0, "#2a6fd6", "Normal"), (1, "#d62a2a", "Risk")]:
            ax.scatter(B[yte == c, 0] * sd[0] + mu[0], B[yte == c, 1] * sd[1] + mu[1], s=18, c=col, label=ad, alpha=.8)
        f1 = __import__("sklearn.metrics", fromlist=["f1_score"]).f1_score(yte, clf.predict(B))
        ax.set_title(f"{kernel.upper()} kernel (test F1 = {f1:.2f})")
        ax.set_xlabel(config.BOUNDARY_FEATURES[0] + " (1. dönem notu)"); ax.set_ylabel(config.BOUNDARY_FEATURES[1] + " (2. dönem notu)")
        ax.legend(loc="lower right")
    fig.tight_layout()
    return _kaydet(fig, "model_4_karar_siniri.png")
