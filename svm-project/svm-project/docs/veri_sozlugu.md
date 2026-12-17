# Veri Sözlüğü

**Kaynak:** UCI Machine Learning Repository – *Student Performance* (Cortez & Silva, 2008)  
**Bağlantı:** https://archive.ics.uci.edu/dataset/320/student+performance  
**Lisans:** CC BY 4.0  
**Kullanılan dosya:** `student-por.csv` (Portekizce dersi), 649 öğrenci × 33 sütun, ayırıcı `;`, eksik değer yok.

İki Portekiz lisesinden (Gabriel Pereira – GP, Mousinho da Silveira – MS) okul raporları ve anketlerle toplanmış veridir.

## Sütunlar

| Sütun | Tür | Açıklama |
|---|---|---|
| school | kategorik | Okul (GP / MS) |
| sex | kategorik | Cinsiyet (F / M) |
| age | sayısal | Yaş (15–22) |
| address | kategorik | Ev adresi türü (U: kentsel, R: kırsal) |
| famsize | kategorik | Aile büyüklüğü (LE3: ≤3, GT3: >3) |
| Pstatus | kategorik | Ebeveynlerin birliktelik durumu (T: birlikte, A: ayrı) |
| Medu | sıralı (0–4) | Annenin eğitimi (0: yok … 4: yüksek öğrenim) |
| Fedu | sıralı (0–4) | Babanın eğitimi |
| Mjob | kategorik | Annenin işi (teacher, health, services, at_home, other) |
| Fjob | kategorik | Babanın işi |
| reason | kategorik | Bu okulu seçme nedeni (home, reputation, course, other) |
| guardian | kategorik | Vasi (mother, father, other) |
| traveltime | sıralı (1–4) | Evden okula yolculuk süresi (1: <15 dk … 4: >1 saat) |
| studytime | sıralı (1–4) | Haftalık çalışma süresi (1: <2 saat … 4: >10 saat) |
| failures | sayısal | Daha önce kaldığı ders sayısı |
| schoolsup | ikili | Ek okul desteği (yes/no) |
| famsup | ikili | Aile eğitim desteği |
| paid | ikili | Ders içeriğinde ücretli ek kurs |
| activities | ikili | Okul dışı etkinlik |
| nursery | ikili | Anaokuluna gitti mi |
| higher | ikili | Yüksek öğrenim almak istiyor mu |
| internet | ikili | Evde internet erişimi |
| romantic | ikili | İlişkisi var mı |
| famrel | sıralı (1–5) | Aile ilişkilerinin kalitesi |
| freetime | sıralı (1–5) | Okul sonrası boş zaman |
| goout | sıralı (1–5) | Arkadaşlarla dışarı çıkma |
| Dalc | sıralı (1–5) | Hafta içi alkol tüketimi |
| Walc | sıralı (1–5) | Hafta sonu alkol tüketimi |
| health | sıralı (1–5) | Mevcut sağlık durumu |
| **absences** | sayısal | **Devamsızlık sayısı (0–32)** |
| **G1** | sayısal (0–20) | **1. dönem notu (ara sınav notu)** |
| **G2** | sayısal (0–20) | **2. dönem notu (ara sınav notu)** |
| G3 | sayısal (0–20) | Final notu → **hedef değişkenin kaynağı, özelliklerden çıkarılır** |

## Bu projede türetilen hedef değişken

`risk = 1` eğer **G3 < 10** (dersten kalma sınırı altında), aksi halde `risk = 0`.

| Sınıf | Öğrenci | Oran |
|---|---|---|
| 0 – Normal | 549 | %84,6 |
| 1 – Risk altında | 100 | %15,4 |

## Notlar

- **G3 özelliklerden çıkarılmıştır.** Hedef doğrudan G3'ten üretildiği için G3'ü özellik olarak kullanmak veri sızıntısı olurdu.
- **G1 ve G2 kullanılmaktadır.** Bunlar dönem içi ara sınav notlarıdır; yılın ortasında bilinir ve "erken uyarı" amacına uygundur.
- Veri setinde "ödev teslim oranı" sütunu yoktur; ona en yakın göstergeler `studytime`, `failures` ve `paid` sütunlarıdır.
- **Tek kişilik mahremiyet notu:** Veri setinde isim veya kimlik bilgisi yoktur.
