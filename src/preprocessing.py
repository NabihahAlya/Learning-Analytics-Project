"""Definisi target, skenario timing (leakage), strategi split, imputasi,
encoding, dan scaling untuk data OULAD terpadu.

Semua transformasi yang "belajar" dari data (imputer, encoder, scaler)
dibungkus dalam ColumnTransformer lalu Pipeline, sehingga hanya di-fit pada
data latih (dan pada tiap fold CV) -- tidak ada kebocoran dari data uji.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

# ---------------------------------------------------------------------------
# Konstanta domain OULAD
# ---------------------------------------------------------------------------
TARGET_SOURCE = "final_result"
TARGET = "target"
ID_COLUMNS = ["id_student"]

SENSITIVE_ATTRIBUTES = ["gender", "disability", "imd_band", "age_band", "highest_education"]
DEMOGRAPHIC_ATTRIBUTES = SENSITIVE_ATTRIBUTES + ["region"]

CATEGORICAL_FEATURES = ["code_module", "code_presentation", "gender", "region",
                        "highest_education", "imd_band", "age_band", "disability"]
NUMERIC_FEATURES = ["num_of_prev_attempts", "studied_credits", "date_registration",
                    "total_vle_clicks", "avg_assessment_score"]
ACTIVITY_FEATURES = ["total_vle_clicks", "avg_assessment_score", "studied_credits",
                     "num_of_prev_attempts", "date_registration"]
# variabel yang baru tersedia setelah perkuliahan berjalan (dibuang pada Early Warning)
ASSESSMENT_FEATURES = ["avg_assessment_score"]

# kode kelas multi-kelas diurutkan dari hasil terburuk ke terbaik
CLASS_ORDER = ["Withdrawn", "Fail", "Pass", "Distinction"]
FAVORABLE_RESULTS = {"Pass", "Distinction"}
BINARY_LABELS = {0: "Fail/Withdrawn (Berisiko)", 1: "Pass/Distinction (Lulus)"}

MISSING_GROUP = "Tidak diketahui"

# urutan natural kategori ordinal (untuk tampilan grafik)
CATEGORY_ORDER = {
    "imd_band": ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%",
                 "60-70%", "70-80%", "80-90%", "90-100%", MISSING_GROUP],
    "age_band": ["0-35", "35-55", "55<="],
    "highest_education": ["No Formal quals", "Lower Than A Level", "A Level or Equivalent",
                          "HE Qualification", "Post Graduate Qualification"],
    "disability": ["N", "Y"],
    "gender": ["F", "M"],
}

TARGET_MODES = {"binary": "Biner", "multiclass": "Multiclass"}
TIMING_MODES = {"early": "Early Warning (Tanpa Nilai Asesmen)",
                "progressive": "Progressive Tracking (Dengan Nilai Asesmen)"}
SPLIT_MODES = {"random": "Random Split", "temporal": "Temporal / Semester Split",
               "module": "Module / Mata Kuliah Split"}
IMPUTATION_MODES = {"impute": "Impute Median/Modus", "drop": "Drop Missing Values"}
SCALERS = {"None": None, "MinMaxScaler": MinMaxScaler,
           "StandardScaler": StandardScaler, "RobustScaler": RobustScaler}


# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------
def add_target(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Tambahkan kolom `target` (int) sesuai mode biner atau multi-kelas."""
    df = df[df[TARGET_SOURCE].isin(CLASS_ORDER)].copy()
    if mode == "binary":
        df[TARGET] = df[TARGET_SOURCE].isin(FAVORABLE_RESULTS).astype(int)
    else:
        df[TARGET] = df[TARGET_SOURCE].map({c: i for i, c in enumerate(CLASS_ORDER)}).astype(int)
    return df


def target_labels(mode: str) -> dict[int, str]:
    return dict(BINARY_LABELS) if mode == "binary" else dict(enumerate(CLASS_ORDER))


def favorable(y, mode: str) -> np.ndarray:
    """Hasil menguntungkan (lulus) sebagai 0/1 -- dasar seluruh metrik fairness.
    Pada multi-kelas, prediksi Pass atau Distinction dianggap hasil positif."""
    y = np.asarray(y)
    return (y == 1).astype(int) if mode == "binary" else (y >= CLASS_ORDER.index("Pass")).astype(int)


def sensitive_groups(df: pd.DataFrame, attr: str) -> pd.Series:
    """Nilai atribut sensitif untuk audit; nilai kosong menjadi grup tersendiri."""
    return df[attr].astype(object).where(df[attr].notna(), MISSING_GROUP).astype(str)


def order_groups(attr: str, groups) -> list[str]:
    present = [str(g) for g in pd.unique(np.asarray(groups))]
    order = CATEGORY_ORDER.get(attr)
    if not order:
        return sorted(present)
    return [g for g in order if g in present] + sorted(g for g in present if g not in order)


# ---------------------------------------------------------------------------
# Fitur
# ---------------------------------------------------------------------------
def candidate_features(df: pd.DataFrame, timing: str, split: str) -> list[str]:
    """Fitur yang BOLEH dipakai pada skenario ini.

    - Early Warning: variabel asesmen dibuang (belum ada sebelum perkuliahan berjalan).
    - Temporal split: code_presentation menjadi variabel pemisah, bukan fitur.
    - Module split: code_module menjadi variabel pemisah, bukan fitur
      (modul uji tidak pernah terlihat saat latih).
    """
    feats = [c for c in CATEGORICAL_FEATURES + NUMERIC_FEATURES if c in df.columns]
    if timing == "early":
        feats = [c for c in feats if c not in ASSESSMENT_FEATURES]
    if split == "temporal":
        feats = [c for c in feats if c != "code_presentation"]
    if split == "module":
        feats = [c for c in feats if c != "code_module"]
    return feats


def default_features(candidates: list[str]) -> list[str]:
    # code_presentation adalah penanda kohort, bukan karakteristik mahasiswa
    return [c for c in candidates if c != "code_presentation"]


def split_feature_types(df: pd.DataFrame, features: list[str]) -> tuple[list[str], list[str]]:
    num = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in features if c not in num]
    return num, cat


def to_model_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Matriks X mentah dengan tipe yang aman untuk scikit-learn
    (kolom teks pandas 3 dikonversi ke object, numerik ke float)."""
    X = df[features].copy()
    for c in features:
        if pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype(float)
        else:
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    return X


# ---------------------------------------------------------------------------
# Missing value
# ---------------------------------------------------------------------------
def apply_missing_strategy(df: pd.DataFrame, features: list[str], strategy: str) -> pd.DataFrame:
    """Strategi 'drop' membuang baris yang memiliki nilai kosong pada fitur terpilih.
    Strategi 'impute' tidak mengubah baris; imputasi dilakukan di dalam pipeline."""
    if strategy == "drop" and features:
        return df.dropna(subset=features)
    return df


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
def split_data(df: pd.DataFrame, strategy: str, *, test_size: float = 0.2,
               random_state: int = 42, train_values=(), test_values=()) -> tuple[pd.Index, pd.Index]:
    """Kembalikan (indeks latih, indeks uji). ValueError berisi pesan untuk pengguna."""
    if strategy == "random":
        y = df[TARGET]
        stratify = y if y.value_counts().min() >= 2 else None
        tr, te = train_test_split(df.index, test_size=test_size,
                                  random_state=random_state, stratify=stratify)
        return pd.Index(tr), pd.Index(te)

    col = "code_presentation" if strategy == "temporal" else "code_module"
    label = "semester" if strategy == "temporal" else "modul"
    train_values, test_values = list(train_values), list(test_values)
    if not train_values or not test_values:
        raise ValueError(f"Pilih minimal satu {label} untuk data latih dan satu untuk data uji.")
    overlap = sorted(set(train_values) & set(test_values))
    if overlap:
        raise ValueError(f"{label.capitalize()} {', '.join(overlap)} dipilih sebagai data latih "
                         "sekaligus data uji. Kedua kelompok harus terpisah.")
    tr = df.index[df[col].isin(train_values)]
    te = df.index[df[col].isin(test_values)]
    if len(tr) == 0 or len(te) == 0:
        raise ValueError(f"Data latih atau data uji kosong untuk {label} yang dipilih.")
    if df.loc[tr, TARGET].nunique() < 2:
        raise ValueError("Data latih hanya memuat satu kelas target, sehingga model tidak dapat dilatih.")
    return tr, te


def describe_split(strategy: str, *, test_size=None, random_state=None,
                   train_values=(), test_values=()) -> str:
    if strategy == "random":
        return f"Random, uji {test_size:.0%}, seed {random_state}"
    kind = "Temporal" if strategy == "temporal" else "Module"
    return f"{kind}, latih {', '.join(train_values)}, uji {', '.join(test_values)}"


# ---------------------------------------------------------------------------
# Transformer
# ---------------------------------------------------------------------------
def build_preprocessor(num_features: list[str], cat_features: list[str],
                       imputation: str, scaler: str) -> ColumnTransformer:
    num_steps, cat_steps = [], []
    if imputation == "impute":
        num_steps.append(("imputer", SimpleImputer(strategy="median")))
        cat_steps.append(("imputer", SimpleImputer(strategy="most_frequent")))
    scaler_cls = SCALERS.get(scaler)
    if scaler_cls is not None:
        num_steps.append(("scaler", scaler_cls()))
    cat_steps.append(("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)))

    transformers = []
    if num_features:
        transformers.append(("num", Pipeline(num_steps) if num_steps else "passthrough", num_features))
    if cat_features:
        transformers.append(("cat", Pipeline(cat_steps), cat_features))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
