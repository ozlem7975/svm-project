# 🎓 SVM ile Öğrenci Başarısı ve Okulu Bırakma Riski Tahmini

Bir öğrencinin dersi geçip geçemeyeceğini **final sınavından önce** tahmin edebilirsek, öğretmen o öğrenciye zamanında destek olabilir. Bu projede **devamsızlık, ara sınav notları (G1, G2) ve çalışma alışkanlıklarına** bakarak **risk altındaki öğrencileri erken tespit etmeye** çalışıyoruz. Problem, **Destek Vektör Makineleri (SVM)** ve **Kernel Trick** ile ikili sınıflandırma olarak çözülüyor. Doğrusal SVM ayrıca **NumPy ile sıfırdan** yazıldı.

## Veri seti

**Student Performance** — UCI Machine Learning Repository ([bağlantı](https://archive.ics.uci.edu/dataset/320/student+performance), CC BY 4.0)

- `student-por.csv`: Portekizce dersi, **649 öğrenci × 33 sütun**, eksik değer yok.
- Devamsızlık (`absences`), dönem notları (`G1`, `G2`, `G3`), çalışma süresi, geçmiş başarısızlık, aile ve sosyal bilgiler.
- **Hedef değişken (türetildi):** final notu `G3 < 10` ise `risk = 1`, değilse `0`. → 549 normal, **100 riskli** (%15,4).
- Ayrıntılar için: [`docs/veri_sozlugu.md`](docs/veri_sozlugu.md)

## Proje yapısı

```
├── app/app.py                  # Canlı demo (Streamlit)
├── .streamlit/config.toml      # Demo teması
├── data/
│   ├── raw/student-por.csv     # UCI orijinal dosyası
│   └── processed/              # train.csv, test.csv, meta.json
├── docs/veri_sozlugu.md        # Sütun açıklamaları, kaynak, lisans
├── models/
│   ├── svm_sklearn.joblib      # Eğitilmiş en iyi sklearn SVM
│   └── svm_model.json          # En iyi parametreler, sıfırdan SVM ağırlıkları
├── notebooks/
│   ├── 01_eda.ipynb            # Keşifçi veri analizi
│   ├── 02_on_isleme.ipynb      # Temizleme, kodlama, ayrım, ölçekleme
│   └── 03_svm_model.ipynb      # Sıfırdan SVM, GridSearch, Kernel Trick, metrikler, yorum
├── reports/
│   ├── figures/                # Tüm grafikler
│   ├── sonuclar.csv            # Sonuç tablosu
│   └── grid_sonuclari.csv      # GridSearch çapraz doğrulama skorları
├── src/
│   ├── config.py               # Tüm sabitler
│   ├── veri_isleme.py          # Ön işleme hattı
│   ├── svm_scratch.py          # NumPy ile sıfırdan doğrusal SVM
│   ├── egitim.py               # Eğitim, GridSearch, değerlendirme
│   ├── grafikler.py            # Rapor grafikleri
│   └── eda_grafikleri.py       # EDA grafiklerini üretir
├── tests/test_proje.py         # 12 birim testi
├── PLAN.md                     # Proje planı ve ödev kriteri eşleştirmesi
├── requirements.txt
└── README.md
```

## Kurulum ve çalıştırma

```bash
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

python -m src.veri_isleme        # data/processed/ üretir
python -m src.eda_grafikleri     # EDA grafikleri
python -m src.egitim             # model, sonuçlar ve grafikler
jupyter notebook                 # notebooks/ klasöründeki 01 → 02 → 03'ü sırayla çalıştır
pytest                           # testler
streamlit run app/app.py         # canlı demo
```

> Hazır modeller ve sonuçlar depoda zaten var; demo ve testler doğrudan çalışır. Yukarıdaki komutlar her şeyi sıfırdan yeniden üretir.

## Canlı demo (`streamlit run app/app.py`)

| Sekme | İçerik |
|---|---|
| 🏠 Proje | Problem, SVM sezgisi, marj / C / Kernel Trick formülleri, proje akışı, sözlük |
| 📡 Veri | Veri özeti, sınıf dağılımı, korelasyon ısı haritası, değişkenlerin sınıflara göre dağılımı |
| 🔍 Karar Sınırı | İki özellik, kernel, C ve gamma seçerek SVM'in karar sınırını canlı görme |
| 🎮 Risk Hesaplayıcı | Bir öğrencinin notlarını girip modelin riskli / normal kararını izleme |
| 🏆 Sonuçlar | Metrikler, karışıklık matrisleri, grafikler ve yorum |

## Ön işleme (veri sızıntısını önleyen sıra)

1. **Temizleme:** Eksik değer kontrolü (sayısal → medyan, kategorik → mod). Bu veride eksik değer yok.
2. **Hedef üretimi:** `risk = (G3 < 10)`. **`G3` özelliklerden çıkarıldı**, aksi halde cevabı baştan bilirdik.
3. **Encoding:** 17 kategorik sütun One-Hot ile kodlandı (`drop_first=True`) → 41 özellik.
4. **Ayrım:** %80 eğitim (519) / %20 test (130), `stratify` ile risk oranı korunarak, `random_state=42`.
5. **Ölçekleme:** `StandardScaler`, **yalnızca eğitim verisine** fit edildi.
6. **Parametre seçimi:** `GridSearchCV`, **yalnızca eğitim verisinde**, 5 katlı çapraz doğrulama, ölçüt F1.

## Modeller

- **Sıfırdan doğrusal SVM** (`src/svm_scratch.py`): hinge loss + L2 düzenlileştirme, gradyan inişi, sınıf ağırlıklı.
- **scikit-learn SVC:** `kernel ∈ {linear, rbf}`, `C ∈ {0.1, 1, 10, 100}`, `gamma ∈ {scale, 0.01, 0.1}`, `class_weight="balanced"`.
- **Baz çizgi:** Hep "Normal" diyen model. Accuracy'nin yanıltıcı olduğunu göstermek için.

## Sonuçlar (test seti: 130 öğrenci, 20'si riskli)

| Model | Accuracy | Precision | Recall | F1 | Yanlış alarm (FP) | Kaçırılan (FN) |
|---|---|---|---|---|---|---|
| Baz çizgi (hep Normal) | 0,846 | 0,000 | 0,00 | 0,000 | 0 | 20 |
| SVM (sıfırdan, linear) | 0,823 | 0,462 | 0,90 | 0,610 | 21 | 2 |
| **SVM (sklearn, linear, en iyi)** | **0,915** | **0,667** | **0,90** | **0,766** | **9** | **2** |
| SVM (sklearn, RBF, en iyi C/gamma) | 0,892 | 0,600 | 0,90 | 0,720 | 12 | 2 |

En iyi parametreler (GridSearchCV): `kernel = linear`, `C = 10` (5 katlı çapraz doğrulama F1 = 0,718).

![Model karşılaştırması](reports/figures/model_2_metrik_karsilastirma.png)
![Karar sınırı: Linear ve RBF](reports/figures/model_4_karar_siniri.png)

### Yorum

- **Accuracy yanıltıcıdır.** Hiçbir şey öğrenmeyen baz çizgi bile %84,6 Accuracy alır, ama riskli öğrencilerin hiçbirini yakalayamaz.
- **Recall = 0,90.** En iyi model 20 riskli öğrencinin **18'ini yakaladı**, 2'sini kaçırdı. Erken uyarı sisteminde riskli öğrenciyi kaçırmak, gereksiz alarm vermekten daha maliyetli olduğu için asıl ölçüt budur.
- **Precision = 0,67.** 9 öğrenciye gereksiz alarm verildi. Bu, riskli öğrencileri kaçırmamanın kabul edilebilir bedelidir.
- **Linear kernel yeterli.** RBF (Kernel Trick), bu veride ek kazanç sağlamadı: çapraz doğrulamada her C değerinde linear kernel RBF'den iyi veya eşit çıktı. Ayrım büyük ölçüde G1 ve G2 notlarıyla doğrusal olarak yapılabiliyor (riskle korelasyonları −0,56 ve −0,59).
- **Devamsızlık tek başına zayıf bir gösterge** (riskle korelasyon ≈ 0,09). Riskli öğrencilerin ortalama devamsızlığı 4,6, normallerinki 3,5.
- **Sıfırdan SVM** aynı Recall'a ulaştı ama daha fazla yanlış alarm verdi. Parametreleri ayarlanmadığı ve basit gradyan inişi kullandığı için beklenen bir fark.
- **Sınırlama:** Test setinde yalnızca 20 riskli öğrenci var; bu yüzden sonuçlar çapraz doğrulama skoruyla birlikte okunmalı. Ayrıca veri iki Portekiz lisesine aittir, başka okullara genellenmeyebilir.

## Kaynaklar

- Cortez, P., & Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance.* Proceedings of 5th FUture BUsiness TEChnology Conference (FUBUTEC 2008), 5–12.
- Cortes, C., & Vapnik, V. (1995). *Support-vector networks.* Machine Learning, 20, 273–297.
- Boser, B. E., Guyon, I. M., & Vapnik, V. N. (1992). *A training algorithm for optimal margin classifiers.* COLT '92.
- Pedregosa, F. vd. (2011). *Scikit-learn: Machine Learning in Python.* JMLR, 12, 2825–2830.
