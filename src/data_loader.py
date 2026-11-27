"""Ingestion OULAD: membaca arsip .zip mentah atau .csv terpadu, lalu
melakukan agregasi dan penggabungan (merge) sepenuhnya di memori.

Modul ini tidak bergantung pada Streamlit agar bisa diuji dan dijalankan
dari terminal. Caching (`@st.cache_data`) dipasang di app.py.

Struktur OULAD yang relevan (lihat OULAD.names):
    studentInfo.csv        : 1 baris per (id_student, code_module, code_presentation)
    studentVle.csv         : log klik harian -> dijumlahkan menjadi total_vle_clicks
    studentAssessment.csv  : nilai per (id_assessment, id_student) -- TIDAK memuat
                             code_module/code_presentation, sehingga harus
                             digabung dengan assessments.csv terlebih dahulu
    assessments.csv        : peta id_assessment -> (code_module, code_presentation)
    studentRegistration.csv: (opsional) date_registration
Nilai hilang pada file asli ditulis sebagai "?".

Membangun dataset default dari arsip UCI:
    python -m src.data_loader path/ke/open+university+learning+analytics+dataset.zip
"""
from __future__ import annotations

import io
import posixpath
import sys
import zipfile
from pathlib import Path

import pandas as pd

KEYS = ["id_student", "code_module", "code_presentation"]
NA_VALUES = ["?", ""]

# nama berkas (huruf kecil) di dalam arsip UCI
RAW_FILES = {
    "studentInfo": "studentinfo.csv",
    "studentVle": "studentvle.csv",
    "studentAssessment": "studentassessment.csv",
    "assessments": "assessments.csv",
    "studentRegistration": "studentregistration.csv",  # opsional
}
REQUIRED_RAW = ["studentInfo", "studentVle", "studentAssessment", "assessments"]

# kolom minimal agar CSV terpadu bisa dipakai untuk analisis fairness
REQUIRED_MERGED = ["code_module", "code_presentation", "gender", "disability",
                   "imd_band", "age_band", "highest_education", "final_result"]

MERGED_COLUMNS = [
    "id_student", "code_module", "code_presentation", "gender", "region",
    "highest_education", "imd_band", "age_band", "num_of_prev_attempts",
    "studied_credits", "disability", "date_registration",
    "total_vle_clicks", "avg_assessment_score", "final_result",
]


# (sumber tabel, peran dalam riset, penjelasan operasional) -- dirujuk dari OULAD.names
DATA_DICTIONARY = {
    "id_student": ("studentInfo", "Kunci",
                   "Nomor identitas unik mahasiswa. Tidak dipakai sebagai fitur."),
    "code_module": ("studentInfo", "Kunci / fitur kategorikal",
                    "Kode modul atau mata kuliah. Terdapat 7 modul, yaitu AAA sampai GGG. Dipakai sebagai pemisah pada Module Split."),
    "code_presentation": ("studentInfo", "Kunci / penanda semester",
                          "Kode periode, terdiri dari tahun diikuti huruf B untuk periode yang dimulai Februari "
                          "atau J untuk periode yang dimulai Oktober. Dipakai sebagai pemisah pada Temporal Split."),
    "gender": ("studentInfo", "Atribut sensitif", "Jenis kelamin mahasiswa, F untuk perempuan dan M untuk laki-laki."),
    "region": ("studentInfo", "Fitur kategorikal",
               "Wilayah geografis tempat tinggal mahasiswa selama presentasi modul."),
    "highest_education": ("studentInfo", "Atribut sensitif",
                          "Tingkat pendidikan tertinggi saat masuk ke presentasi modul."),
    "imd_band": ("studentInfo", "Atribut sensitif",
                 "Kelompok Index of Multiple Deprivation dari tempat tinggal mahasiswa. Kelompok 0-10% adalah "
                 "wilayah paling tertinggal. Dipakai sebagai gambaran status sosial ekonomi. Nilai yang tidak "
                 "diketahui pada data asli dianggap kosong."),
    "age_band": ("studentInfo", "Atribut sensitif", "Kelompok usia mahasiswa, yaitu di bawah 35 tahun, 35 sampai 55 tahun, dan 55 tahun ke atas."),
    "num_of_prev_attempts": ("studentInfo", "Fitur numerik",
                             "Berapa kali mahasiswa pernah mengambil modul ini sebelumnya."),
    "studied_credits": ("studentInfo", "Fitur numerik",
                        "Total kredit modul yang sedang diambil mahasiswa."),
    "disability": ("studentInfo", "Atribut sensitif",
                   "Menunjukkan apakah mahasiswa menyatakan memiliki disabilitas, Y untuk ya dan N untuk tidak."),
    "date_registration": ("studentRegistration", "Fitur numerik",
                          "Selisih hari antara registrasi dan awal periode. Nilai negatif berarti mahasiswa mendaftar "
                          "sebelum periode dimulai. Kolom date_unregistration tidak dipakai karena membocorkan label Withdrawn."),
    "total_vle_clicks": ("studentVle (agregasi)", "Fitur aktivitas",
                         "Total klik pada materi belajar daring (VLE) untuk setiap mahasiswa, modul, dan periode. "
                         "Nilai 0 berarti mahasiswa tidak pernah membuka VLE. Mencakup seluruh durasi periode."),
    "avg_assessment_score": ("studentAssessment dan assessments (agregasi)", "Fitur asesmen",
                             "Rata-rata nilai asesmen untuk setiap mahasiswa, modul, dan periode, dengan rentang 0 sampai 100. "
                             "Nilai di bawah 40 berarti gagal. Kosong berarti mahasiswa tidak mengumpulkan asesmen. "
                             "Kolom ini tidak dipakai pada skenario Early Warning."),
    "final_result": ("studentInfo", "Sumber label target",
                     "Hasil akhir mahasiswa, yaitu Distinction, Pass, Fail, atau Withdrawn."),
    "target": ("Turunan", "Label target",
               "Pada mode biner, Pass dan Distinction bernilai 1, sedangkan Fail dan Withdrawn bernilai 0. "
               "Pada mode multi-kelas, Withdrawn bernilai 0, Fail 1, Pass 2, dan Distinction 3."),
}


class DataIngestionError(ValueError):
    """Kesalahan format data yang pesannya aman ditampilkan ke pengguna."""


# ---------------------------------------------------------------------------
# Pembersihan & agregasi
# ---------------------------------------------------------------------------
def clean_student_info(df: pd.DataFrame) -> pd.DataFrame:
    """Rapikan nilai kategorikal studentInfo agar konsisten."""
    df = df.copy()
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].str.strip()
    if "imd_band" in df.columns:
        # di OULAD asli band 10-20 ditulis tanpa tanda persen
        df["imd_band"] = df["imd_band"].replace({"10-20": "10-20%"})
    return df


def aggregate_vle(student_vle: pd.DataFrame) -> pd.DataFrame:
    """total_vle_clicks = sum(sum_click) per mahasiswa-modul-presentasi."""
    vle = student_vle[KEYS + ["sum_click"]].copy()
    vle["sum_click"] = pd.to_numeric(vle["sum_click"], errors="coerce")
    out = (vle.groupby(KEYS, observed=True, as_index=False)["sum_click"].sum()
              .rename(columns={"sum_click": "total_vle_clicks"}))
    for k in ("code_module", "code_presentation"):
        out[k] = out[k].astype(str)
    return out


def aggregate_assessment(student_assessment: pd.DataFrame,
                         assessments: pd.DataFrame) -> pd.DataFrame:
    """avg_assessment_score = mean(score) per mahasiswa-modul-presentasi.

    studentAssessment hanya memiliki id_assessment, sehingga modul & presentasi
    diambil dari assessments.csv.
    """
    sa = student_assessment[["id_assessment", "id_student", "score"]].copy()
    sa["score"] = pd.to_numeric(sa["score"], errors="coerce")
    amap = assessments[["id_assessment", "code_module", "code_presentation"]]
    sa = sa.merge(amap, on="id_assessment", how="inner")
    return (sa.groupby(KEYS, as_index=False)["score"].mean()
              .rename(columns={"score": "avg_assessment_score"}))


def merge_oulad(info: pd.DataFrame, vle_agg: pd.DataFrame, assess_agg: pd.DataFrame,
                registration: pd.DataFrame | None = None) -> pd.DataFrame:
    """Left join studentInfo dengan hasil agregasi VLE, asesmen, dan registrasi."""
    df = clean_student_info(info)
    df = df.merge(vle_agg, on=KEYS, how="left")
    # mahasiswa tanpa satu pun log VLE berarti 0 klik, bukan data hilang
    df["total_vle_clicks"] = df["total_vle_clicks"].fillna(0)
    df = df.merge(assess_agg, on=KEYS, how="left")  # NaN = tidak ada asesmen
    if registration is not None and "date_registration" in registration.columns:
        reg = registration[KEYS + ["date_registration"]].copy()
        reg["date_registration"] = pd.to_numeric(reg["date_registration"], errors="coerce")
        # date_unregistration sengaja TIDAK diambil: nilainya hanya terisi untuk
        # mahasiswa Withdrawn sehingga membocorkan label target.
        df = df.merge(reg, on=KEYS, how="left")
    cols = [c for c in MERGED_COLUMNS if c in df.columns]
    return df[cols]


# ---------------------------------------------------------------------------
# Pembacaan sumber data
# ---------------------------------------------------------------------------
def _read_csv(src, **kwargs) -> pd.DataFrame:
    return pd.read_csv(src, na_values=NA_VALUES, keep_default_na=True, **kwargs)


def _read_student_vle(src) -> pd.DataFrame:
    # file terbesar (~10 juta baris): baca kolom yang perlu saja dengan tipe hemat memori
    return _read_csv(src, usecols=KEYS + ["sum_click"],
                     dtype={"code_module": "category", "code_presentation": "category",
                            "id_student": "int64", "sum_click": "float32"})


def _read_raw_table(name: str, src) -> pd.DataFrame:
    return _read_student_vle(src) if name == "studentVle" else _read_csv(src)


def _metadata_for_table(name: str, filename: str, table: pd.DataFrame,
                        columns: list[str], status: str, sample: pd.DataFrame | None = None) -> dict:
    """Buat record metadata untuk tabel yang sudah dibaca oleh pipeline."""
    return {
        "name": filename,
        "rows": len(table),
        "columns_count": len(columns),
        "columns": columns,
        "sample": (sample if sample is not None else table.head(5)).copy(),
        "status": status,
    }


def _integrated_metadata(df: pd.DataFrame, filename: str = "oulad_merged.csv") -> dict:
    """Metadata untuk CSV terpadu/default yang tidak memiliki arsip mentah."""
    return {
        "mode": "integrated",
        "csv_files": [filename],
        "files": [{
            "name": filename,
            "rows": len(df),
            "columns_count": len(df.columns),
            "columns": list(df.columns),
            "sample": df.head(5).copy(),
            "status": "Data ini sudah dalam bentuk gabungan, sehingga tidak ada berkas mentah yang diproses pada sesi ini.",
        }],
    }


def validate_merged(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_MERGED if c not in df.columns]
    if missing:
        raise DataIngestionError(
            "CSV tidak dikenali sebagai data OULAD terpadu. Kolom wajib yang tidak "
            f"ditemukan: {', '.join(missing)}. Unggah arsip .zip asli dari UCI atau "
            "CSV hasil penggabungan (mis. data/oulad_merged.csv).")
    df = clean_student_info(df)
    for col in ("num_of_prev_attempts", "studied_credits", "date_registration",
                "total_vle_clicks", "avg_assessment_score"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_from_zip(data: bytes, return_metadata: bool = False):
    """Baca arsip .zip OULAD dan, bila diminta, kembalikan metadata lineage."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise DataIngestionError("Berkas .zip rusak atau bukan arsip ZIP yang valid.") from e
    with zf:
        csvs = {}
        for n in zf.namelist():
            base = posixpath.basename(n).lower()
            if base.endswith(".csv") and not n.startswith("__MACOSX"):
                csvs.setdefault(base, n)

        if RAW_FILES["studentInfo"] not in csvs:
            # arsip berisi satu CSV terpadu
            if len(csvs) == 1:
                with zf.open(next(iter(csvs.values()))) as fh:
                    merged = validate_merged(_read_csv(fh))
                result = (merged, _integrated_metadata(merged, next(iter(csvs))))
                return result if return_metadata else merged
            raise DataIngestionError(
                "studentInfo.csv tidak ditemukan di dalam arsip. Isi arsip: "
                + (", ".join(sorted(csvs)) or "(tidak ada CSV)"))

        missing = [RAW_FILES[k] for k in REQUIRED_RAW if RAW_FILES[k] not in csvs]
        if missing:
            raise DataIngestionError(
                f"Berkas wajib tidak ditemukan di arsip: {', '.join(missing)}. "
                "Gunakan arsip OULAD lengkap dari UCI Machine Learning Repository.")

        tables = {}
        metadata = {
            "mode": "zip",
            "csv_files": sorted(csvs),
            "files": [],
        }
        statuses = {
            "studentInfo": "Tabel induk yang memuat profil mahasiswa dan hasil akhir.",
            "studentVle": (
                "Jumlah klik pada setiap aktivitas dihitung untuk tiap mahasiswa, modul, dan periode. "
                "Hasilnya ditambahkan ke tabel induk."
            ),
            "studentAssessment": (
                "Nilai rerata asesmen dihitung untuk setiap mahasiswa, modul, dan periode setelah "
                "pencocokan dengan berkas assessments.csv. Hasilnya ditambahkan ke tabel induk."
            ),
            "assessments": "Berkas referensi untuk mencocokkan nomor asesmen dengan kode modul dan periode.",
            "studentRegistration": (
                "Informasi tambahan mengenai tanggal registrasi. Data ditambahkan ke tabel induk."
            ),
        }
        for name, fname in RAW_FILES.items():
            if fname in csvs:
                with zf.open(csvs[fname]) as fh:
                    columns = list(_read_csv(fh, nrows=0).columns)
                with zf.open(csvs[fname]) as fh:
                    sample = _read_csv(fh, nrows=5)
                with zf.open(csvs[fname]) as fh:
                    tables[name] = _read_raw_table(name, fh)
                metadata["files"].append(_metadata_for_table(
                    name, fname, tables[name], columns, statuses[name], sample))

        known_paths = {csvs[RAW_FILES[name]] for name in RAW_FILES if RAW_FILES[name] in csvs}
        for fname in sorted(set(csvs.values()) - known_paths):
            with zf.open(fname) as fh:
                extra = _read_csv(fh)
            metadata["files"].append(_metadata_for_table(
                "other", posixpath.basename(fname), extra, list(extra.columns),
                "Informasi tambahan yang tidak digunakan dalam penggabungan."))

    merged = merge_oulad(
        tables["studentInfo"],
        aggregate_vle(tables["studentVle"]),
        aggregate_assessment(tables["studentAssessment"], tables["assessments"]),
        tables.get("studentRegistration"),
    )
    return (merged, metadata) if return_metadata else merged


def load_from_folder(folder: str | Path) -> pd.DataFrame:
    """Sama seperti load_from_zip, untuk folder hasil ekstraksi."""
    folder = Path(folder)
    found = {p.name.lower(): p for p in folder.glob("*.csv")}
    missing = [RAW_FILES[k] for k in REQUIRED_RAW if RAW_FILES[k] not in found]
    if missing:
        raise DataIngestionError(f"Berkas tidak ditemukan di {folder}: {', '.join(missing)}")
    tables = {name: _read_raw_table(name, found[f])
              for name, f in RAW_FILES.items() if f in found}
    return merge_oulad(
        tables["studentInfo"],
        aggregate_vle(tables["studentVle"]),
        aggregate_assessment(tables["studentAssessment"], tables["assessments"]),
        tables.get("studentRegistration"),
    )


def load_uploaded(name: str, data: bytes, return_metadata: bool = False):
    """Titik masuk untuk berkas dari st.file_uploader (.zip atau .csv)."""
    if name.lower().endswith(".zip"):
        return load_from_zip(data, return_metadata=return_metadata)
    if name.lower().endswith(".csv"):
        merged = validate_merged(_read_csv(io.BytesIO(data)))
        if return_metadata:
            return merged, _integrated_metadata(merged, name)
        return merged
    raise DataIngestionError("Format berkas tidak didukung. Gunakan .zip atau .csv.")


def load_merged_csv(path: str | Path) -> pd.DataFrame:
    return validate_merged(_read_csv(path))


# ---------------------------------------------------------------------------
# CLI: membangun data/oulad_merged.csv
# ---------------------------------------------------------------------------
def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 1
    src = Path(argv[0])
    out = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parent.parent / "data" / "oulad_merged.csv"
    df = load_from_folder(src) if src.is_dir() else load_from_zip(src.read_bytes())
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df):,} baris x {df.shape[1]} kolom -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
