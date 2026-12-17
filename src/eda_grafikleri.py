"""EDA grafiklerini üretir:  python -m src.eda_grafikleri"""
from src import grafikler
from src.veri_isleme import fill_missing, load_raw, make_target

if __name__ == "__main__":
    df = make_target(fill_missing(load_raw()))
    grafikler.sinif_dagilimi(df); grafikler.devamsizlik_boxplot(df); grafikler.korelasyon(df)
    print("EDA grafikleri reports/figures/ altına kaydedildi.")
