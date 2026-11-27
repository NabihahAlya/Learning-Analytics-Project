"""Learning Analytics.

Platform riset interaktif untuk mengukur performa model prediksi kelulusan
mahasiswa pada Open University Learning Analytics Dataset (OULAD) sekaligus
mengaudit keadilan (fairness) model di bawah skenario pembagian data berbeda.

Jalankan:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import html
import importlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone

from src import data_loader as dl
from src import metrics as mt
from src import modeling as md
from src import preprocessing as pp
from src import visualization as viz

APP_TITLE = "Learning Analytics"
RESEARCH_TITLE = ("Analisis Pengaruh Skenario Pembagian Data terhadap Algorithmic Fairness pada "
                  "Sistem Prediksi Performa Akademik Mahasiswa Berbasis Machine Learning")
ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "oulad_merged.csv"
UCI_URL = "https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset"
OU_URL = "https://analyse.kmi.open.ac.uk/open_dataset"
SMALL_GROUP = 30

st.set_page_config(page_title=APP_TITLE, layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container {padding-top: 2.4rem; max-width: 1440px;}
.metric-card {background:#F4F6FA; border:1px solid #E2E8F0; border-radius:10px;
              padding:14px 16px; height:100%;}
.metric-card .mc-label {color:#475569; font-size:.76rem; font-weight:600; letter-spacing:.03em;
                        text-transform:uppercase; margin:0;}
.metric-card .mc-value {color:#1E293B; font-size:1.6rem; font-weight:700; line-height:1.25; margin:4px 0 0;}
.metric-card .mc-sub {color:#475569; font-size:.8rem; margin:4px 0 0;}
.metric-card.is-fair {border-left:4px solid #16A34A;}
.metric-card.is-unfair {border-left:4px solid #DC2626;}
.mc-badge {display:inline-block; font-size:.7rem; font-weight:700; padding:1px 8px; border-radius:999px;
           margin-left:6px; text-transform:none; letter-spacing:0;}
.mc-badge.fair {background:#DCFCE7; color:#166534;}
.mc-badge.unfair {background:#FEE2E2; color:#991B1B;}
.status-banner {display:flex; gap:14px; align-items:center; border:1px solid; border-radius:10px;
                padding:14px 18px; margin:4px 0 14px;}
.status-banner.fair {background:#F0FDF4; border-color:#16A34A;}
.status-banner.unfair {background:#FEF2F2; border-color:#DC2626;}
.status-banner .sb-icon {flex:none; width:34px; height:34px; border-radius:50%; display:flex;
                         align-items:center; justify-content:center; color:#FFFFFF; font-weight:800;}
.status-banner.fair .sb-icon {background:#16A34A;}
.status-banner.unfair .sb-icon {background:#DC2626;}
.status-banner .sb-title {font-weight:800; font-size:1.05rem; letter-spacing:.03em; margin:0;}
.status-banner.fair .sb-title {color:#166534;}
.status-banner.unfair .sb-title {color:#991B1B;}
.status-banner .sb-text {color:#1E293B; font-size:.9rem; margin:2px 0 0;}
div[data-testid="stExpander"] {margin-top:1.25rem; margin-bottom:1rem;}
div[data-testid="stExpander"] details > summary {padding:0.9rem 1.25rem;}
div[data-testid="stExpanderDetails"] {padding:1.5rem 1.75rem 1.75rem !important;}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Helper tampilan
# =============================================================================
def esc(x) -> str:
    return html.escape(str(x))


def f3(x) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x:.3f}"


def metric_card(label: str, value: str, sub: str | None = None, status: bool | None = None) -> None:
    cls, badge = "", ""
    if status is not None:
        cls = " is-fair" if status else " is-unfair"
        badge = (f'<span class="mc-badge {"fair" if status else "unfair"}">'
                 f'{"di bawah ambang" if status else "melebihi ambang"}</span>')
    sub_html = f'<p class="mc-sub">{sub}</p>' if sub else ""
    st.markdown(f'<div class="metric-card{cls}"><p class="mc-label">{label}{badge}</p>'
                f'<p class="mc-value">{value}</p>{sub_html}</div>', unsafe_allow_html=True)


def status_banner(fair: bool, title: str, text: str) -> None:
    kind, icon = ("fair", "✓") if fair else ("unfair", "!")
    st.markdown(f'<div class="status-banner {kind}"><div class="sb-icon">{icon}</div>'
                f'<div><p class="sb-title">{title}</p><p class="sb-text">{text}</p></div></div>',
                unsafe_allow_html=True)


def chart(fig, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config=viz.PLOTLY_CONFIG, key=key)


# =============================================================================
# Data (di-cache agar pipeline pembacaan hanya dieksekusi sekali)
# =============================================================================
@st.cache_data(show_spinner=False)
def load_default_dataset(path: str, mtime: float):
    df = dl.load_merged_csv(path)
    return df, dl._integrated_metadata(df)


@st.cache_data(show_spinner=False, max_entries=3)
def load_uploaded_dataset(file_key: str, name: str, _upload):
    payload = _upload.getvalue()
    try:
        return dl.load_uploaded(name, payload, return_metadata=True)
    except TypeError as exc:
        # Streamlit dapat mempertahankan modul import lama saat hanya app.py
        # yang memicu rerun. Muat ulang producer agar signature terbaru dipakai.
        if "return_metadata" not in str(exc):
            raise
        importlib.reload(dl)
        return dl.load_uploaded(name, payload, return_metadata=True)


@st.cache_data(show_spinner=False, max_entries=16)
def prepare_experiment(df_key: str, _df: pd.DataFrame, features: tuple, imputation: str, scaler: str,
                       split: str, split_params_json: str) -> dict:
    """Missing-value strategy -> split -> matriks X/y -> preprocessor (belum di-fit).

    `df_key` (sumber data + mode target) menggantikan hashing DataFrame di setiap rerun."""
    df = _df
    params = json.loads(split_params_json)
    features = list(features)
    data = pp.apply_missing_strategy(df, features, imputation)
    train_idx, test_idx = pp.split_data(data, split, **params)
    num, cat = pp.split_feature_types(data, features)
    preprocessor = pp.build_preprocessor(num, cat, imputation, scaler)
    X_train = pp.to_model_frame(data.loc[train_idx], features)
    X_test = pp.to_model_frame(data.loc[test_idx], features)
    fitted = clone(preprocessor).fit(X_train)  # fit HANYA pada data latih
    head = fitted.transform(X_train.head(8))
    return {
        "data": data, "train_idx": train_idx, "test_idx": test_idx,
        "X_train": X_train, "X_test": X_test,
        "y_train": data.loc[train_idx, pp.TARGET].to_numpy(),
        "y_test": data.loc[test_idx, pp.TARGET].to_numpy(),
        "num": num, "cat": cat, "preprocessor": preprocessor,
        "n_dropped": len(df) - len(data), "n_encoded": head.shape[1],
        "encoded_head": pd.DataFrame(head, columns=fitted.get_feature_names_out()),
    }


def build_dictionary(raw: pd.DataFrame, df: pd.DataFrame, target_mode: str) -> pd.DataFrame:
    rows = []
    for col in list(raw.columns) + [pp.TARGET]:
        s = df[col] if col == pp.TARGET else raw[col]
        source, role, desc = dl.DATA_DICTIONARY.get(
            col, ("Berkas unggahan", "–", "Kolom tambahan dari berkas unggahan."))
        if col == pp.TARGET:
            desc = ("Biner. Pass dan Distinction diberi nilai 1, sedangkan Fail dan Withdrawn diberi nilai 0." if target_mode == "binary" else
                    "Multi-kelas. Withdrawn bernilai 0, Fail bernilai 1, Pass bernilai 2, dan Distinction bernilai 3.")
        if pd.api.types.is_integer_dtype(s):
            dtype = "integer"
        elif pd.api.types.is_numeric_dtype(s):
            dtype = "float"
        else:
            dtype = "nominal (teks)"
        rows.append({"Kolom": col, "Tipe Data": dtype, "Sumber Tabel": source, "Peran": role,
                     "Nilai Unik": int(s.nunique()), "Missing": int(s.isna().sum()),
                     "Penjelasan Operasional": desc})
    return pd.DataFrame(rows)


def render_ingestion_summary(metadata: dict) -> None:
    """Tampilkan inventaris file mentah dan lineage yang menghasilkan dataset aktif."""
    files = metadata.get("files", [])
    if metadata.get("mode") == "integrated":
        st.info(
            "Dataset yang dimuat adalah versi terintegrasi, dengan 32.593 baris dan 15 kolom. "
            "Arsip mentah tidak diunggah pada sesi ini. Data ini disusun dengan studentInfo "
            "sebagai tabel induk, lalu ditambah ringkasan klik dari studentVle dan rerata nilai "
            "dari studentAssessment yang dicocokkan melalui assessments."
        )

    inventory = pd.DataFrame([
        {
            "Nama File": item["name"],
            "Jumlah Baris": item["rows"],
            "Jumlah Kolom": item["columns_count"],
            "Daftar Kolom Asli": ", ".join(item["columns"]),
            "Keterangan Penggunaan": item["status"],
        }
        for item in files
    ])
    st.markdown("##### Inventaris Berkas Mentah dalam Arsip")
    st.dataframe(
        inventory,
        hide_index=True,
        width="stretch",
        column_config={
            "Nama File": st.column_config.TextColumn(width="medium"),
            "Jumlah Baris": st.column_config.NumberColumn(width="small"),
            "Jumlah Kolom": st.column_config.NumberColumn(width="small"),
            "Daftar Kolom Asli": st.column_config.TextColumn(width="large"),
            "Keterangan Penggunaan": st.column_config.TextColumn(width="large"),
        },
    )

    st.markdown("##### Skema Alur Penggabungan Data")
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Tabel Induk", "studentInfo.csv", "Profil mahasiswa dan hasil akhir.")
    with c2:
        metric_card("Total Klik Aktivitas", "total_vle_clicks", "Jumlah klik dari aktivitas belajar.")
    with c3:
        metric_card("Nilai Asesmen", "avg_assessment_score", "Rerata nilai pada seluruh asesmen.")
    st.caption(
        "Penggabungan data menggunakan identitas mahasiswa, kode modul, dan periode. "
        "Nilai asesmen dicocokkan dengan berkas assessments.csv menggunakan nomor asesmen "
        "agar kode modul dan periode dapat diketahui."
    )

    preview_items = [item for item in files if item["name"].lower() in {
        "studentinfo.csv", "studentvle.csv", "studentassessment.csv"
    }]
    if preview_items:
        names = [item["name"] for item in preview_items]
        selected_name = st.selectbox("Pilih tabel mentah untuk preview", names,
                                     key="raw_table_preview")
        selected = next(item for item in preview_items if item["name"] == selected_name)
        st.caption("Kolom asli: " + ", ".join(selected["columns"]))
        st.dataframe(selected["sample"], hide_index=True, width="stretch")


# =============================================================================
# State
# =============================================================================
st.session_state.setdefault("run", None)
st.session_state.setdefault("exp_log", [])
st.session_state.setdefault("experiment_started", False)
st.session_state.setdefault("experiment_source_key", None)


# =============================================================================
# SIDEBAR: EXPERIMENT & PIPELINE CONFIGURATION
# =============================================================================
with st.sidebar:
    st.markdown("## Experiment Configuration")

    # ---- 1. Data source -------------------------------------------------------
    st.markdown("#### 1. Data Source")
    upload = st.file_uploader(
        "Upload File", type=["zip", "csv"],
        help="Arsip .zip asli OULAD dari UCI (studentInfo, studentVle, studentAssessment, "
             "assessments, opsional studentRegistration) atau CSV terpadu hasil penggabungan.")
    has_default = DEFAULT_DATA.exists()
    use_default = st.checkbox(
        "Gunakan Dataset Default OULAD", value=False, disabled=not has_default,
        help="Memuat data/oulad_merged.csv (32.593 baris hasil penggabungan OULAD). "
             "Hapus centang untuk memakai berkas yang Anda unggah.")

    raw, ingestion_metadata, source_label, source_key, load_error = None, None, "", "", None
    if use_default and has_default:
        mtime = DEFAULT_DATA.stat().st_mtime
        raw, ingestion_metadata = load_default_dataset(str(DEFAULT_DATA), mtime)
        source_label, source_key = "Dataset default OULAD", f"default:{mtime}"
        if upload is not None:
            st.caption("Berkas unggahan diabaikan selama dataset default dicentang.")
    elif upload is not None:
        file_key = f"{upload.name}:{upload.size}:{upload.file_id}"
        try:
            with st.spinner("Memproses..."):
                raw, ingestion_metadata = load_uploaded_dataset(file_key, upload.name, upload)
            source_label, source_key = upload.name, file_key
        except dl.DataIngestionError as e:
            load_error = str(e)
        except Exception as e:  # noqa: BLE001 - tampilkan ke pengguna, jangan crash
            load_error = f"Berkas tidak dapat dibaca ({type(e).__name__}: {e})."

    if load_error:
        st.error(load_error)
    elif raw is not None:
        st.caption(f"Berhasil diproses")

    if raw is not None:
        # Sumber data baru harus memulai eksperimen dari keadaan kosong.
        if st.session_state["experiment_source_key"] != source_key:
            st.session_state["experiment_source_key"] = source_key
            st.session_state["experiment_started"] = False
            st.session_state["run"] = None

        # ---- 2. Target & leakage ----------------------------------------------
        st.divider()
        st.markdown("#### 2. Target & Leakage Configuration")
        target_mode = st.radio("Target Format", list(pp.TARGET_MODES),
                               format_func=pp.TARGET_MODES.get, horizontal=True)
        timing = st.radio(
            "Prediction Timing Scenario", list(pp.TIMING_MODES), format_func=pp.TIMING_MODES.get,
            help="Early Warning menghapus variabel asesmen untuk menilai risiko sebelum perkuliahan "
                 "berjalan. Progressive Tracking menyertakan rata-rata nilai asesmen.")

        # ---- 3. Split strategy -----------------------------------------------
        st.divider()
        st.markdown("#### 3. Split Strategy (Variabel Kunci)")
        split = st.radio("Skenario Pembagian", list(pp.SPLIT_MODES),
                         format_func=pp.SPLIT_MODES.get, index=1)
        seed = 42
        if split == "random":
            test_size = st.slider("Test Size", 0.10, 0.40, 0.20, 0.05)
            seed = int(st.number_input("Random State", min_value=0, max_value=999_999, value=42, step=1))
            split_params = {"test_size": float(test_size), "random_state": seed}
        elif split == "temporal":
            opts = sorted(str(v) for v in raw["code_presentation"].dropna().unique())
            d_train = [p for p in opts if p.startswith("2013")] or opts[:-1]
            d_test = [p for p in opts if p not in d_train]
            tr_v = st.multiselect("Train Semesters", opts, default=d_train, key=f"sem_tr::{source_key}")
            te_v = st.multiselect("Test Semesters", opts, default=d_test, key=f"sem_te::{source_key}")
            split_params = {"train_values": tr_v, "test_values": te_v}
        else:
            opts = sorted(str(v) for v in raw["code_module"].dropna().unique())
            d_train = [m for m in ("AAA", "BBB") if m in opts] or opts[: len(opts) // 2]
            d_test = [m for m in ("CCC", "DDD") if m in opts] or [m for m in opts if m not in d_train]
            tr_v = st.multiselect("Train Modules", opts, default=d_train, key=f"mod_tr::{source_key}")
            te_v = st.multiselect("Test Modules", opts, default=d_test, key=f"mod_te::{source_key}")
            split_params = {"train_values": tr_v, "test_values": te_v}

        # ---- 4. Fairness audit ------------------------------------------------
        st.divider()
        st.markdown("#### 4. Fairness Audit Configuration")
        sensitive_attr = st.selectbox("Sensitif Atribut", pp.SENSITIVE_ATTRIBUTES)
        threshold = st.slider("Fairness Threshold", 0.05, 0.25, 0.10, 0.01,
                              help="Batas toleransi disparitas. Model dinyatakan adil bila nilai DPD tidak melebihi ambang ini.")

        # ---- 5. Preprocessing -------------------------------------------------
        st.divider()
        st.markdown("#### 5. Preprocessing Configuration")
        imputation = st.selectbox("Missing Value Imputation", list(pp.IMPUTATION_MODES),
                                  format_func=pp.IMPUTATION_MODES.get)
        scaler = st.selectbox("Feature Scaler", list(pp.SCALERS), index=2)

        st.divider()
        if st.button(
            "Jalankan Eksperimen",
            type="primary",
            use_container_width=True,
            help="Tampilkan data, siapkan pipeline, dan aktifkan seluruh hasil setelah konfigurasi selesai.",
        ):
            st.session_state["experiment_started"] = True
            st.session_state["run"] = None
            st.rerun()


# =============================================================================
# MAIN PANEL
# =============================================================================
st.title(APP_TITLE)
st.caption(RESEARCH_TITLE)

if raw is None:
    st.info("Centang **Gunakan Dataset Default OULAD** atau unggah dataset "
            f"untuk memulai. Dataset asli tersedia di [UCI Machine Learning Repository]({UCI_URL}) ")
    st.stop()

df = pp.add_target(raw, target_mode)
labels = pp.target_labels(target_mode)
outcome = df[pp.TARGET].map(labels)
outcome_order = list(viz.OUTCOME_COLORS[target_mode])
split_desc = pp.describe_split(split, **split_params)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Overview", "EDA", "Preprocessing", "Modeling", "Evaluation & Fairness Audit"])


# =============================================================================
# TAB 1: OVERVIEW
# =============================================================================
with tab1:
    n_missing = int(raw.isna().sum().sum())
    pass_rate = raw["final_result"].isin(pp.FAVORABLE_RESULTS).mean()
    c = st.columns(4)
    with c[0]:
        uniq = f"{raw['id_student'].nunique():,} id_student unik" if "id_student" in raw else None
        metric_card("Total Mahasiswa (Baris)", f"{len(raw):,}", uniq)
    with c[1]:
        metric_card("Total Fitur (Kolom)", f"{raw.shape[1]}", "hasil penggabungan tabel OULAD")
    with c[2]:
        metric_card("Persentase Missing Value", f"{n_missing / raw.size:.2%}", f"{n_missing:,} sel kosong")
    with c[3]:
        metric_card("Overall Pass Rate", f"{pass_rate:.1%}", "Pass + Distinction")

    with st.expander("Arsitektur dan Ringkasan Penggabungan Berkas Dataset", expanded=True):
        render_ingestion_summary(ingestion_metadata)

    st.subheader("Penjelasan Kolom Data")
    st.caption("Setiap baris mewakili satu mahasiswa pada satu periode modul. Baris dibedakan "
               "berdasarkan kombinasi id_student, code_module, dan code_presentation.")
    st.dataframe(build_dictionary(raw, df, target_mode), hide_index=True, width="stretch",
                 column_config={"Penjelasan Operasional": st.column_config.TextColumn(width="large")})

    st.subheader("Pratinjau Data")
    n_preview = st.slider("Jumlah baris pratinjau", 5, 50, 10)
    st.dataframe(raw.head(n_preview), width="stretch")


# =============================================================================
# TAB 2: EDA (ketimpangan historis)
# =============================================================================
with tab2:
    st.caption("Mengidentifikasi ketimpangan historis pada label asli **sebelum** pemodelan. "
               "Disparitas yang sudah ada di data berpotensi dipelajari dan direproduksi oleh model.")
    demo_opts = [a for a in pp.DEMOGRAPHIC_ATTRIBUTES if a in df.columns]
    num_opts = [f for f in pp.ACTIVITY_FEATURES if f in df.columns]
    c1, c2, c3 = st.columns([1, 1, 0.7], vertical_alignment="bottom")
    eda_attr = c1.selectbox("Atribut demografi", demo_opts,
                            index=demo_opts.index(sensitive_attr) if sensitive_attr in demo_opts else 0)
    eda_num = c2.selectbox("Fitur numerik aktivitas", num_opts) if num_opts else None
    log1p = c3.checkbox("Skala log(1 + x)", value=True, help="Cocok untuk total_vle_clicks yang sangat menceng.")

    groups = pp.sensitive_groups(df, eda_attr)
    order = pp.order_groups(eda_attr, groups)
    fav = pd.Series(pp.favorable(df[pp.TARGET], target_mode), index=df.index)
    rate = fav.groupby(groups).mean().reindex(order)
    gap = float(rate.max() - rate.min())

    st.markdown(f"##### Komposisi hasil akhir per kelompok `{eda_attr}`")
    left, right = st.columns([3, 1])
    with left:
        chart(viz.outcome_by_group(groups, outcome, order, outcome_order, target_mode, eda_attr))
    with right:
        metric_card("Selisih Kelulusan Historis", f"{gap * 100:.1f} pp",
                    f"tertinggi: {esc(rate.idxmax())} ({rate.max():.1%})<br>"
                    f"terendah: {esc(rate.idxmin())} ({rate.min():.1%})",
                    status=gap <= threshold)
        st.caption("Selisih antara tingkat kelulusan tertinggi dan terendah antar kelompok, dihitung dari label asli. "
                   "Konsepnya sama dengan DPD, tetapi dihitung dari data, bukan dari hasil prediksi.")

    b1, b2 = st.columns(2)
    with b1:
        st.markdown(f"##### Sebaran `{eda_num}` per hasil akhir" if eda_num else "##### Sebaran fitur")
        if eda_num:
            chart(viz.numeric_by_outcome(df[eda_num].astype(float), outcome, outcome_order,
                                         target_mode, eda_num, log1p))
        else:
            st.info("Tidak ada fitur numerik aktivitas pada dataset ini.")
    with b2:
        st.markdown("##### Korelasi Pearson antara fitur numerik dan label biner")
        corr_cols = [c for c in pp.NUMERIC_FEATURES if c in df.columns]
        if len(corr_cols) >= 1:
            corr_df = df[corr_cols].astype(float).assign(**{"lulus (biner)": fav.astype(float)})
            chart(viz.correlation_heatmap(corr_df.corr(method="pearson")))
        else:
            st.info("Butuh minimal satu fitur numerik untuk heatmap korelasi.")


# =============================================================================
# TAB 3: PREPROCESSING (transformasi & audit distribusi split)
# =============================================================================
with tab3:
    candidates = pp.candidate_features(df, timing, split)
    features = st.multiselect(
        "Fitur prediktor (X) yang disertakan dalam model", candidates,
        default=pp.default_features(candidates),
        key=f"features::{timing}::{split}::{source_key}",
        help="Keluarkan atribut sensitif untuk menguji skenario 'fairness through unawareness'.")

    notes = []
    if timing == "early" and any(c in df.columns for c in pp.ASSESSMENT_FEATURES):
        notes.append("`avg_assessment_score` dikeluarkan (Early Warning: nilai asesmen belum tersedia).")
    if timing == "early" and "total_vle_clicks" in features:
        notes.append("`total_vle_clicks` dihitung dari **seluruh** durasi presentasi. Untuk skenario "
                     "Early Warning murni, pertimbangkan mengeluarkannya karena berpotensi membocorkan "
                     "informasi pasca-awal perkuliahan.")
    if split == "temporal":
        notes.append("`code_presentation` dipakai sebagai pemisah data, bukan fitur.")
    if split == "module":
        notes.append("`code_module` dipakai sebagai pemisah data, bukan fitur (modul uji tidak pernah "
                     "terlihat saat latih).")
    notes.append(f"Atribut sensitif `{sensitive_attr}` "
                 + ("**ikut** menjadi fitur model." if sensitive_attr in features
                    else "**tidak** dipakai sebagai fitur (hanya untuk audit)."))
    st.caption("  \n".join(notes))

    ctx, ctx_error = None, None
    if not st.session_state["experiment_started"]:
        st.info(
            "Overview dan EDA sudah tersedia. Pilih fitur serta konfigurasi lainnya, "
            "lalu tekan **Jalankan Eksperimen** di sidebar untuk menyiapkan pipeline."
        )
    elif not features:
        ctx_error = "Pilih minimal satu fitur prediktor di tab Preprocessing."
    else:
        try:
            with st.spinner("Menyiapkan split dan transformasi..."):
                ctx = prepare_experiment(f"{source_key}|{target_mode}", df, tuple(features),
                                         imputation, scaler, split, json.dumps(split_params, sort_keys=True))
        except ValueError as e:
            ctx_error = str(e)

    if not st.session_state["experiment_started"]:
        pass
    elif ctx_error:
        st.error(ctx_error)
    else:
        n_tr, n_te, n_feat = len(ctx["train_idx"]), len(ctx["test_idx"]), len(features)
        st.markdown("##### Dimensi matriks fitur")
        c = st.columns(4)
        with c[0]:
            metric_card("X Latih · Sebelum", f"{n_tr:,} × {n_feat}",
                        f"{len(ctx['num'])} numerik · {len(ctx['cat'])} kategorikal")
        with c[1]:
            metric_card("X Latih · Sesudah", f"{n_tr:,} × {ctx['n_encoded']}",
                        f"One-Hot Encoding + {esc(scaler if scaler != 'None' else 'tanpa scaling')}")
        with c[2]:
            metric_card("X Uji · Sebelum", f"{n_te:,} × {n_feat}", f"{n_te / (n_tr + n_te):.0%} dari data terpakai")
        with c[3]:
            metric_card("X Uji · Sesudah", f"{n_te:,} × {ctx['n_encoded']}",
                        "transformer di-fit hanya pada data latih")
        if ctx["n_dropped"]:
            st.caption(f"Strategi **Drop Missing Values** membuang {ctx['n_dropped']:,} baris "
                       f"({ctx['n_dropped'] / len(df):.1%}) yang memiliki nilai kosong pada fitur terpilih.")
        unused = len(ctx["data"]) - n_tr - n_te
        if unused > 0:
            st.caption(f"{unused:,} baris tidak termasuk semester/modul latih maupun uji yang dipilih.")
        with st.expander("Sampel matriks hasil transformasi (8 baris data latih)"):
            st.dataframe(ctx["encoded_head"].round(3), width="stretch")

        data = ctx["data"]
        g_tr = pp.sensitive_groups(data.loc[ctx["train_idx"]], sensitive_attr)
        g_te = pp.sensitive_groups(data.loc[ctx["test_idx"]], sensitive_attr)
        g_order = pp.order_groups(sensitive_attr, list(g_tr) + list(g_te))
        shift = (g_tr.value_counts(normalize=True).reindex(g_order, fill_value=0)
                 - g_te.value_counts(normalize=True).reindex(g_order, fill_value=0)).abs()

        y_tr_lab = pd.Series(ctx["y_train"]).map(labels)
        y_te_lab = pd.Series(ctx["y_test"]).map(labels)
        drift = (y_tr_lab.value_counts(normalize=True).reindex(outcome_order, fill_value=0)
                 - y_te_lab.value_counts(normalize=True).reindex(outcome_order, fill_value=0)).abs()

        d1, d2 = st.columns(2)
        with d1:
            st.markdown(f"##### Distribusi grup sensitif `{sensitive_attr}`: Latih vs Uji")
            chart(viz.train_test_proportions(g_tr, g_te, g_order, sensitive_attr))
            st.caption(f"Pergeseran proporsi terbesar: **{shift.max() * 100:.1f} pp** "
                       f"(kelompok {esc(shift.idxmax())}).")
        with d2:
            st.markdown("##### Target Label Drift: Latih vs Uji")
            chart(viz.train_test_proportions(y_tr_lab, y_te_lab, outcome_order, "Kelas target"))
            st.caption(f"Pergeseran rasio kelas terbesar: **{drift.max() * 100:.1f} pp** "
                       f"(kelas {esc(drift.idxmax())}).")

signature = json.dumps({"src": source_key, "target": target_mode, "timing": timing, "split": split,
                        "split_params": split_params, "imputation": imputation, "scaler": scaler,
                        "features": sorted(features)}, sort_keys=True)
sig_hash = hashlib.md5(signature.encode()).hexdigest()[:10]


# =============================================================================
# TAB 4: MODELING
# =============================================================================
def hyperparameter_widgets(name: str) -> dict:
    d = md.DEFAULT_PARAMS[name]
    if name == "Logistic Regression":
        return {"C": st.select_slider("C (regularisasi)", [0.01, 0.1, 1.0, 10.0, 100.0], value=d["C"], key="hp_lr_c")}
    if name == "Decision Tree":
        return {"max_depth": st.slider("max_depth", 2, 30, d["max_depth"], key="hp_dt_depth")}
    if name == "Random Forest":
        return {"n_estimators": st.slider("n_estimators", 50, 500, d["n_estimators"], 50, key="hp_rf_n"),
                "max_depth": st.slider("max_depth (isi 0 untuk tanpa batas)", 0, 30, d["max_depth"], key="hp_rf_depth")}
    if name == "Gradient Boosting":
        return {"n_estimators": st.slider("n_estimators", 50, 500, d["n_estimators"], 50, key="hp_gb_n"),
                "learning_rate": st.select_slider("learning_rate", [0.01, 0.05, 0.1, 0.2, 0.3],
                                                  value=d["learning_rate"], key="hp_gb_lr"),
                "max_depth": st.slider("max_depth (isi 0 untuk tanpa batas)", 0, 15, d["max_depth"], key="hp_gb_depth")}
    return {"n_neighbors": st.slider("n_neighbors (k)", 1, 50, d["n_neighbors"], key="hp_knn_k")}


def fairness_for_all_attributes(y_test, y_pred, groups_test: dict) -> dict:
    yt, yp = pp.favorable(y_test, target_mode), pp.favorable(y_pred, target_mode)
    out = {}
    for attr, g in groups_test.items():
        _, summ = mt.audit(yt, yp, g)
        for k, v in summ.items():
            out[f"{k} · {attr}"] = v
    return out


with tab4:
    if ctx is None:
        st.info(ctx_error or "Lengkapi konfigurasi di tab Preprocessing terlebih dahulu.")
    else:
        st.caption(f"Data latih **{len(ctx['train_idx']):,}** baris, data uji **{len(ctx['test_idx']):,}** "
                   f"baris, {len(features)} fitur, pembagian data {esc(split_desc)}.")
        models = st.multiselect("Algoritma", md.MODEL_NAMES,
                                default=["Logistic Regression", "Random Forest"],
                                help="Algoritma lain bisa ditambahkan melalui menu pilihan ini.")
        params = {}
        with st.expander("Penyetelan hyperparameter dasar"):
            if models:
                for col, name in zip(st.columns(len(models)), models):
                    with col:
                        st.markdown(f"**{name}**")
                        params[name] = hyperparameter_widgets(name)
        for name in models:
            params.setdefault(name, dict(md.DEFAULT_PARAMS[name]))
        cv_folds = st.slider("Jumlah lipatan Cross-Validation (K-Fold CV)", 3, 10, 5)
        st.caption("Gradient Boosting memakai HistGradientBoostingClassifier (scikit-learn). "
                   "CV dilakukan dengan StratifiedKFold pada data latih saja, dan seluruh preprocessing "
                   "di-fit ulang di setiap fold.")
        if "K-Nearest Neighbors" in models and scaler == "None":
            st.warning("K-Nearest Neighbors bekerja berdasarkan jarak. Tanpa scaling, fitur yang nilainya besar, "
                       "misalnya total_vle_clicks, akan mendominasi.")

        if st.button("Latih & Evaluasi Model", type="primary", disabled=not models):
            progress = st.progress(0.0, text="Menyiapkan pelatihan...")
            results, errors = {}, {}
            data = ctx["data"]
            test_df, train_df = data.loc[ctx["test_idx"]], data.loc[ctx["train_idx"]]
            groups_test = {a: pp.sensitive_groups(test_df, a).to_numpy() for a in pp.SENSITIVE_ATTRIBUTES}
            groups_train = {a: pp.sensitive_groups(train_df, a).to_numpy() for a in pp.SENSITIVE_ATTRIBUTES}
            for i, name in enumerate(models):
                progress.progress(i / len(models), text=f"Melatih {name} ({i + 1}/{len(models)}) · "
                                                        f"{cv_folds}-fold CV...")
                try:
                    r = md.train_model(name, params[name], ctx["preprocessor"], ctx["X_train"],
                                       ctx["y_train"], ctx["X_test"], ctx["y_test"],
                                       mode=target_mode, cv_folds=cv_folds, seed=seed)
                    r.pop("pipeline")  # tidak disimpan agar session state tetap ringan
                    r["perf"] = mt.performance_metrics(ctx["y_test"], r["y_pred"], r["y_proba"],
                                                       target_mode, r["classes"])
                    r["params"] = params[name]
                    results[name] = r
                except Exception as e:  # noqa: BLE001
                    errors[name] = f"{type(e).__name__}: {e}"
            progress.empty()

            st.session_state["run"] = {
                "signature": signature, "results": results, "errors": errors,
                "y_test": ctx["y_test"], "y_train": ctx["y_train"],
                "groups_test": groups_test, "groups_train": groups_train,
            }
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            for name, r in results.items():
                st.session_state["exp_log"].append({
                    "Waktu": stamp, "Data": source_label, "Target": pp.TARGET_MODES[target_mode],
                    "Timing": pp.TIMING_MODES[timing].split(" (")[0], "Split": split_desc,
                    "Imputasi": pp.IMPUTATION_MODES[imputation], "Scaler": scaler,
                    "Jumlah Fitur": len(features), "n Latih": len(ctx["train_idx"]),
                    "n Uji": len(ctx["test_idx"]), "Model": name,
                    "Hyperparameter": json.dumps(r["params"]),
                    "CV Accuracy": float(np.nanmean(r["cv_scores"]["Accuracy"])),
                    **r["perf"],
                    **fairness_for_all_attributes(ctx["y_test"], r["y_pred"], groups_test),
                })
            if results:
                st.success(f"{len(results)} model selesai dilatih. Lihat tab **Evaluation & Fairness Audit**.")

        run = st.session_state.get("run")
        if run and run["signature"] == signature:
            for name, err in run["errors"].items():
                st.error(f"{name} gagal dilatih: {err}")
            if run["results"]:
                st.markdown("##### Skor Cross-Validation pada data latih (mean ± std)")
                rows = []
                for name, r in run["results"].items():
                    row = {"Model": name, "Fold": r["cv_folds"]}
                    for k, v in r["cv_scores"].items():
                        row[k] = f"{np.nanmean(v):.3f} ± {np.nanstd(v):.3f}"
                    row["Waktu (detik)"] = round(r["fit_seconds"], 1)
                    rows.append(row)
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        elif run:
            st.warning("Konfigurasi data/split/preprocessing berubah sejak pelatihan terakhir. "
                       "Klik **Latih & Evaluasi Model** untuk melatih ulang.")


# =============================================================================
# TAB 5: EVALUATION & FAIRNESS AUDIT
# =============================================================================
def status_style(v: str) -> str:
    color = {"Adil": "#166534", "Bias": "#991B1B"}.get(v, "#475569")
    return f"color: {color}; font-weight: 700"


def render_evaluation(run: dict) -> None:
    results = run["results"]
    names = list(results)
    y_test = run["y_test"]
    groups = run["groups_test"][sensitive_attr]
    yt_fav = pp.favorable(y_test, target_mode)
    order = pp.order_groups(sensitive_attr, groups)
    ref_default = mt.default_reference(pp.favorable(run["y_train"], target_mode),
                                       run["groups_train"][sensitive_attr])
    if ref_default not in order:
        ref_default = order[0]

    best = max(names, key=lambda n: results[n]["perf"]["F1"])
    c1, c2, c3 = st.columns([1, 1.6, 1])
    model_name = c1.selectbox("Model utama yang dievaluasi", names, index=names.index(best))
    metric_sel = c2.multiselect("Metrik evaluasi", mt.PERFORMANCE_METRICS,
                                default=["Accuracy", "Balanced Accuracy", "F1", "ROC-AUC"])
    reference = c3.selectbox(f"Grup referensi (privileged) · {sensitive_attr}", order,
                             index=order.index(ref_default), key=f"ref::{sensitive_attr}::{sig_hash}",
                             help="Default: kelompok dengan tingkat kelulusan historis tertinggi di data latih.")
    if target_mode == "multiclass":
        st.caption("Pada mode multi-kelas, metrik fairness dihitung dari hasil yang menguntungkan, yaitu "
                   "label atau prediksi Pass dan Distinction.")

    audits = {n: mt.audit(yt_fav, pp.favorable(r["y_pred"], target_mode), groups)
              for n, r in results.items()}

    # ---- Komparasi multi-model ---------------------------------------------
    st.markdown("### Komparasi Multi-Model")
    rows = []
    for n, r in results.items():
        summ = audits[n][1]
        dpd = summ["DPD"]
        status = "–" if not np.isfinite(dpd) else ("Adil" if mt.is_fair(dpd, threshold) else "Bias")
        rows.append({"Model": n, **{m: r["perf"][m] for m in metric_sel}, **summ, "Status": status})
    comp = pd.DataFrame(rows).set_index("Model")
    num_cols = [c for c in comp.columns if c != "Status"]
    st.dataframe(comp.style.format("{:.3f}", subset=num_cols, na_rep="–").map(status_style, subset=["Status"]),
                 width="stretch")
    perf_axis = metric_sel[0] if metric_sel else "F1"
    if perf_axis not in comp:
        comp[perf_axis] = [results[n]["perf"][perf_axis] for n in comp.index]
    st.markdown(f"##### Trade-off {perf_axis} vs Demographic Parity Difference")
    chart(viz.tradeoff_scatter(comp, perf_axis, threshold), key="tradeoff")

    # ---- Audit model terpilih -----------------------------------------------
    by_group, summ = audits[model_name]
    st.markdown(f"### Audit Fairness {model_name} pada atribut `{sensitive_attr}`")
    fair = mt.is_fair(summ["DPD"], threshold)
    if np.isfinite(summ["DPD"]):
        status_banner(
            fair, "MODEL ADIL" if fair else "TERDETEKSI BIAS ALGORITMA",
            f"Nilai Demographic Parity Difference sebesar <b>{summ['DPD']:.3f}</b> "
            f"{'tidak melebihi' if fair else 'melebihi'} ambang {threshold:.2f} pada atribut <b>{esc(sensitive_attr)}</b>, "
            f"dihitung dari data uji sebanyak {len(y_test):,} mahasiswa.")
    else:
        st.info("DPD tidak dapat dihitung karena data uji hanya memuat satu kelompok untuk atribut ini.")

    descriptions = {"DPD": "Selisih selection rate tertinggi dan terendah antar kelompok.",
                    "EOD": "Selisih true positive rate (TPR) tertinggi dan terendah antar kelompok.",
                    "EQOD": "Nilai terbesar antara selisih TPR dan selisih FPR."}
    for col, key in zip(st.columns(3), mt.FAIRNESS_METRICS):
        with col:
            v = summ[key]
            metric_card(f"{mt.FAIRNESS_NAMES[key]} ({key})", f3(v), descriptions[key],
                        status=mt.is_fair(v, threshold) if np.isfinite(v) else None)

    st.markdown("##### Rapor Metrik per Sub-Kelompok")
    report = mt.add_reference_deltas(by_group, reference).reindex(order)
    report.insert(0, "Peran", ["Privileged (referensi)" if g == reference else "Unprivileged"
                               for g in report.index])
    report.index.name = sensitive_attr
    fmt = {c: st.column_config.NumberColumn(format="%.3f") for c in report.columns if c not in ("Peran", "n")}
    fmt["n"] = st.column_config.NumberColumn("n (uji)", format="%d")
    fmt["Base Rate"] = st.column_config.NumberColumn("Base Rate (lulus aktual)", format="%.3f")
    st.dataframe(report, width="stretch", column_config=fmt)
    small = [g for g in report.index if report.loc[g, "n"] < SMALL_GROUP]
    if small:
        st.caption(f"Kelompok dengan n < {SMALL_GROUP} di data uji ({', '.join(map(esc, small))}) "
                   "menghasilkan estimasi yang tidak stabil, sehingga perlu dibaca dengan hati-hati.")
    chart(viz.subgroup_rates(report, reference), key="subgroup_rates")

    # ---- Confusion matrix per sub-kelompok ----------------------------------
    st.markdown("##### Confusion Matrix per Sub-Kelompok")
    st.caption("Angka menunjukkan jumlah mahasiswa. Persentase dan warna menunjukkan proporsi pada setiap baris, yaitu kelas aktual.")
    r = results[model_name]
    class_codes = sorted(labels)
    short = {0: "Berisiko", 1: "Lulus"} if target_mode == "binary" else labels
    cms = mt.subgroup_confusion(y_test, r["y_pred"], groups, class_codes)
    per_row = 4 if target_mode == "binary" else 3
    for i in range(0, len(order), per_row):
        for col, g in zip(st.columns(per_row), order[i:i + per_row]):
            with col:
                chart(viz.confusion_heatmap(cms[g], [short[c] for c in class_codes],
                                            f"{g} (n={int(cms[g].sum()):,})"),
                      key=f"cm::{model_name}::{g}")

    # ---- Feature importance -------------------------------------------------
    st.markdown("##### Feature Importance")
    st.caption("Permutation importance pada fitur asli, yaitu rata-rata penurunan balanced accuracy "
               "ketika satu fitur diacak. Dihitung dengan 3 kali pengulangan dan paling banyak 2.000 sampel data uji. "
               "Berlaku untuk semua algoritma.")
    chart(viz.feature_importance(r["importance"]), key=f"fi::{model_name}")


with tab5:
    run = st.session_state.get("run")
    if ctx is None:
        st.info(ctx_error or "Lengkapi konfigurasi di tab Preprocessing terlebih dahulu.")
    elif not run or not run["results"]:
        st.info("Belum ada model. Latih model di tab **Modeling** dengan tombol **Latih & Evaluasi Model**.")
    elif run["signature"] != signature:
        st.warning("Konfigurasi data, pembagian data, atau preprocessing berubah sejak pelatihan terakhir. Hasil lama "
                   "disembunyikan agar tidak tertukar. Silakan latih ulang di tab **Modeling**.")
    else:
        render_evaluation(run)

    log = st.session_state["exp_log"]
    if log:
        st.divider()
        with st.expander(f"Riwayat Eksperimen ({len(log)} baris), untuk membandingkan antar skenario pembagian data"):
            log_df = pd.DataFrame(log)
            base = ["Waktu", "Timing", "Split", "Target", "Imputasi", "Scaler", "n Latih", "n Uji", "Model",
                    "Accuracy", "Balanced Accuracy", "F1", "ROC-AUC"]
            fair_cols = [f"{k} · {sensitive_attr}" for k in mt.FAIRNESS_METRICS]
            view = log_df[[c for c in base + fair_cols if c in log_df.columns]]
            st.dataframe(view.style.format("{:.3f}", subset=[c for c in view.columns
                                                             if pd.api.types.is_float_dtype(view[c])]),
                         hide_index=True, width="stretch")
            st.caption(f"Kolom fairness ditampilkan untuk atribut `{sensitive_attr}`. "
                       "CSV unduhan memuat kelima atribut sensitif.")
            d1, d2 = st.columns([1, 4])
            d1.download_button("Unduh CSV", log_df.to_csv(index=False).encode("utf-8"),
                               file_name="oulad_fairness_experiments.csv", mime="text/csv")
            if d2.button("Hapus riwayat"):
                st.session_state["exp_log"] = []
                st.rerun()
