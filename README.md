# Öğrenci Başarısı ve Okulu Bırakma Riski Tahmini (SVM & Kernel Trick)

## Projenin Amacı
Devamsızlık, ara sınav notları (G1, G2) ve çalışma alışkanlıklarına göre **risk altındaki öğrencileri erken tespit etmek**. Problem, Destek Vektör Makineleri (SVM) ile ikili sınıflandırma (risk var / yok) olarak ele alınmıştır.

## Veri Kaynağı
- **UCI Machine Learning Repository – Student Performance** (`student-por.csv`)
- Link: https://archive.ics.uci.edu/dataset/320/student+performance
- Hedef değişken: Final notu (G3) < 10 ise `risk = 1`, değilse `0`. (G3 özelliklerden çıkarılmıştır.)

## Yöntem
1. **Ön işleme:** Eksik değer kontrolü, One-Hot kodlama, StandardScaler ile ölçekleme (yalnızca eğitim verisine fit edilerek).
2. **EDA:** Sınıf dağılımı, devamsızlık–risk boxplot'u, korelasyon ısı haritası.
3. **Bölme:** %80 eğitim / %20 test, `stratify` ile sınıf oranı korunmuştur.
4. **Modeller:**
   - NumPy ile sıfırdan yazılmış doğrusal SVM (hinge loss + gradyan inişi)
   - scikit-learn SVC; Linear ve RBF kernel (Kernel Trick), `GridSearchCV` ile C ve gamma seçimi
5. **Metrikler:** Accuracy, Precision, Recall, F1, Confusion Matrix. Riskli öğrenciyi kaçırmak daha maliyetli olduğu için Recall ve F1 öncelikli yorumlanmıştır.

## Sonuçlar
Test setinde (130 öğrenci, 20'si risk altında) elde edilen sonuçlar:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| SVM (sıfırdan, linear) | 0.823 | 0.462 | 0.90 | 0.610 |
| SVM (sklearn, linear) | 0.915 | 0.667 | 0.90 | 0.766 |

En iyi parametreler (GridSearchCV): `kernel = linear`, `C = 10`

Her iki model de riskli öğrencilerin %90'ını (20 öğrenciden 18'ini) yakalamıştır. sklearn modeli daha az yanlış alarm verdiği için daha yüksek Precision ve F1 elde etmiştir. GridSearch'ün RBF yerine linear kernel'i seçmesi, veri setinin doğrusal olarak iyi ayrılabildiğini göstermektedir.

## Nasıl Çalıştırılır
```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
# student-por.csv dosyasını data/ klasörüne koy
jupyter notebook dropout_svm.ipynb
```

## Klasör Yapısı
```
├── data/student-por.csv
├── dropout_svm.ipynb
└── README.md
```
