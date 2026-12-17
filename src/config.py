"""Projedeki tüm sabitler tek yerde."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "student-por.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# Hedef değişken: final notu (G3) bu eşiğin altındaysa öğrenci "risk altında"
TARGET = "risk"
PASS_THRESHOLD = 10
# Hedefi doğrudan belirlediği için özelliklerden çıkarılan sütun (veri sızıntısı önlemi)
LEAK_COLS = ["G3"]

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Sıfırdan yazılan doğrusal SVM ayarları
SCRATCH_PARAMS = dict(lr=0.1, C=1.0, epochs=1500)

# scikit-learn SVC için ızgara araması (yalnızca eğitim verisinde, 5 katlı çapraz doğrulama)
PARAM_GRID = {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1], "kernel": ["linear", "rbf"]}
CV_FOLDS = 5

# Karar sınırı gösterimi için kullanılan iki özellik
BOUNDARY_FEATURES = ("G1", "G2")
