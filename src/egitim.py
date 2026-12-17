"""Model eğitimi ve değerlendirme.

Çalıştırma:  python -m src.egitim      (önce: python -m src.veri_isleme)
Üretilenler: models/svm_model.json, models/svm_sklearn.joblib,
             reports/sonuclar.csv, reports/grid_sonuclari.csv, reports/figures/*.png
"""
import json

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

from src import config, grafikler
from src.svm_scratch import LinearSVMScratch
from src.veri_isleme import load_processed, scaled_arrays


def metrikler(ad, y_true, y_hat):
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat).ravel()
    return {"Model": ad,
            "Accuracy": accuracy_score(y_true, y_hat),
            "Precision": precision_score(y_true, y_hat, zero_division=0),
            "Recall": recall_score(y_true, y_hat),
            "F1": f1_score(y_true, y_hat),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def grid_ara(Xtr, ytr):
    """Yalnızca eğitim verisinde 5 katlı çapraz doğrulama ile parametre seçimi (ölçüt: F1)."""
    grid = GridSearchCV(SVC(class_weight="balanced"), config.PARAM_GRID, cv=config.CV_FOLDS, scoring="f1", n_jobs=-1)
    return grid.fit(Xtr, ytr)


def calistir(kaydet=True):
    train, test, meta = load_processed()
    Xtr, ytr, Xte, yte = scaled_arrays(train, test, meta)

    # 1) Baz çizgi: hep "Normal" tahmin eden model (Accuracy'nin neden yanıltıcı olduğunu gösterir)
    baz = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    # 2) Sıfırdan yazılan doğrusal SVM
    scratch = LinearSVMScratch(**config.SCRATCH_PARAMS).fit(Xtr, ytr)
    # 3) sklearn SVC, GridSearch ile en iyi (kernel, C, gamma)
    grid = grid_ara(Xtr, ytr)
    best = grid.best_estimator_
    # 4) Kernel Trick karşılaştırması için: ızgaradaki en iyi RBF modeli
    cv = pd.DataFrame(grid.cv_results_)
    rbf_satir = cv[cv["param_kernel"] == "rbf"].sort_values("mean_test_score", ascending=False).iloc[0]
    rbf = SVC(kernel="rbf", C=float(rbf_satir["param_C"]), gamma=rbf_satir["param_gamma"],
              class_weight="balanced").fit(Xtr, ytr)

    tahmin = {
        "Baz çizgi (hep Normal)": baz.predict(Xte),
        "SVM (sıfırdan, linear)": scratch.predict(Xte),
        f"SVM (sklearn, {grid.best_params_['kernel']}, en iyi)": best.predict(Xte),
        "SVM (sklearn, RBF, en iyi C/gamma)": rbf.predict(Xte),
    }
    sonuc = pd.DataFrame([metrikler(ad, yte, yh) for ad, yh in tahmin.items()])

    if kaydet:
        config.MODEL_DIR.mkdir(exist_ok=True)
        config.REPORTS.mkdir(exist_ok=True)
        sonuc.round(3).to_csv(config.REPORTS / "sonuclar.csv", index=False)
        cv[["param_kernel", "param_C", "param_gamma", "mean_test_score", "std_test_score", "rank_test_score"]] \
            .sort_values("rank_test_score").round(4).to_csv(config.REPORTS / "grid_sonuclari.csv", index=False)
        joblib.dump(best, config.MODEL_DIR / "svm_sklearn.joblib")
        (config.MODEL_DIR / "svm_model.json").write_text(json.dumps({
            "en_iyi_parametreler": {k: (v if isinstance(v, str) else float(v)) for k, v in grid.best_params_.items()},
            "cv_f1": round(float(grid.best_score_), 4),
            "en_iyi_rbf": {"C": float(rbf_satir["param_C"]), "gamma": str(rbf_satir["param_gamma"]),
                           "cv_f1": round(float(rbf_satir["mean_test_score"]), 4)},
            "sifirdan_svm": {"parametreler": config.SCRATCH_PARAMS, "w": scratch.w.tolist(), "b": float(scratch.b)},
            "ozellikler": meta["feature_names"],
            "n_destek_vektoru": int(best.n_support_.sum()),
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        # grafikler
        grafikler.karisiklik_matrisleri(yte, {k: v for k, v in tahmin.items() if "Baz" not in k})
        grafikler.metrik_karsilastirma(sonuc)
        grafikler.kernel_c_karsilastirma(cv)
        grafikler.karar_siniri(Xtr, ytr, Xte, yte, meta)
    return dict(sonuc=sonuc, grid=grid, cv=cv, best=best, rbf=rbf, scratch=scratch, tahmin=tahmin,
                Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, meta=meta)


if __name__ == "__main__":
    r = calistir()
    print("En iyi parametreler:", r["grid"].best_params_, "| CV F1:", round(r["grid"].best_score_, 3))
    print(r["sonuc"].round(3).to_string(index=False))
