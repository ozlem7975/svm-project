# Proje Planı ve Kriter Eşleştirmesi

**Konu:** Öğrenci Başarısı ve Okulu Bırakma (Dropout) Tahmini – devamsızlık, çalışma alışkanlığı ve ara sınav notlarına göre risk altındaki öğrencileri erken tespit etme.  
**Algoritma:** Destek Vektör Makineleri (SVM) ve Kernel Trick – sınıflandırma  
**Veri seti:** UCI *Student Performance* (`student-por.csv`)

## Ödev kriterleri ve karşılıkları

| Kontrol alanı | Beklenti | Bu projedeki karşılığı |
|---|---|---|
| 1. Veri seti seçimi ve ön işleme | Özgün veri seti; NaN temizleme, encoding, scaling | `data/raw/student-por.csv` (UCI) · `src/veri_isleme.py` · `notebooks/02_on_isleme.ipynb` |
| 2. Keşifçi veri analizi ve görselleştirme | Boyut, tip, istatistik; en az 2-3 anlamlı grafik | `notebooks/01_eda.ipynb` · `reports/figures/eda_*.png` (sınıf dağılımı, devamsızlık boxplot, korelasyon ısı haritası) |
| 3. Model eğitimi ve doğru uygulama | Doğru train/test ayrımı, veri sızıntısı yok, uygun parametreler | `stratify` ile %80/%20 ayrım · ölçekleyici yalnızca eğitime fit · G3 özelliklerden çıkarıldı · parametreler yalnızca eğitimde `GridSearchCV` ile seçildi · `notebooks/03_svm_model.ipynb` · `tests/test_proje.py` |
| 4. Model değerlendirme ve metrik yorumlama | Accuracy, F1, Confusion Matrix vb. ve kısa yorum | `reports/sonuclar.csv` · `reports/figures/model_*.png` · yorumlar 03 numaralı notebook ve `README.md` içinde |
| 5. GitHub teslimi ve kod düzeni | Veri seti, çalıştırılabilir kod, düzenli README.md | Bu depo: veri, `.ipynb` ve `.py` dosyaları, `README.md`, `requirements.txt` |

## İş akışı

1. Veriyi indir ve incele (01_eda)
2. Hedef değişkeni üret, kodla, ayır, ölçekle (02_on_isleme → `data/processed/`)
3. Sıfırdan doğrusal SVM yaz (`src/svm_scratch.py`)
4. sklearn SVC ile Linear ve RBF kernel karşılaştır, `GridSearchCV` ile parametre seç (03_svm_model)
5. Accuracy, Precision, Recall, F1, Confusion Matrix ile değerlendir; baz çizgi ile kıyasla
6. Canlı demo ile sonuçları göster (`streamlit run app/app.py`)

## Metrik seçimi

Veri dengesiz (%15 riskli). Hep "Normal" diyen bir model bile %84,6 Accuracy alır. Bu yüzden Accuracy tek başına yeterli değildir. Erken uyarı sisteminde riskli öğrenciyi kaçırmak (False Negative) yanlış alarmdan daha maliyetli olduğu için **Recall** ve **F1** öncelikli yorumlanır.
