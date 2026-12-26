# OULAD Fairness & Performance Data Mining Testbed

Aplikasi web Streamlit untuk penelitian Tugas Sains Data Edukasi:

> **Analisis Pengaruh Skenario Pembagian Data terhadap Algorithmic Fairness pada Sistem Prediksi
> Performa Akademik Mahasiswa Berbasis Machine Learning**

Aplikasi melatih beberapa model prediksi kelulusan pada
[Open University Learning Analytics Dataset (OULAD)](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset)
dan mengaudit keadilannya (DPD, EOD, EQOD) terhadap atribut sensitif di bawah tiga skenario
pembagian data: **Random**, **Temporal/Semester**, dan **Module/Mata Kuliah**.

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Dataset default (`data/oulad_merged.csv`, 32.593 baris) langsung termuat. Untuk memakai arsip
asli, hapus centang **Gunakan Dataset Default OULAD** lalu unggah
`open+university+learning+analytics+dataset.zip` dari UCI apa adanya (batas unggah 500 MB,
lihat `.streamlit/config.toml`).

## Struktur proyek

```
oulad-fairness-testbed/
├── .streamlit/config.toml      
├── data/
│   ├── oulad_merged.csv        # dataset default hasil penggabungan
│   └── raw_zip_placeholder.txt # petunjuk unggah arsip zip
├── src/
│   ├── data_loader.py          # baca zip/csv, agregasi VLE & asesmen, merge di memori
│   ├── preprocessing.py        # target, skenario leakage, split, imputasi, encoding, scaling
│   ├── modeling.py             # 5 algoritma, K-Fold CV, permutation importance
│   ├── metrics.py              # metrik performa & fairness
│   └── visualization.py        # grafik Plotly bertema terang
├── app.py                      # aplikasi Streamlit
└── requirements.txt
```

## Pipeline data OULAD

| Langkah | Detail |
|---|---|
| Baca | `studentInfo`, `studentVle`, `studentAssessment`, `assessments`, opsional `studentRegistration`. Nilai `?` dibaca sebagai kosong. |
| Agregasi VLE | `total_vle_clicks = sum(sum_click)` per `id_student, code_module, code_presentation`. Mahasiswa tanpa log VLE = 0 klik. |
| Agregasi asesmen | `studentAssessment` tidak punya kolom modul, sehingga digabung dulu dengan `assessments.csv` lewat `id_assessment`, lalu `avg_assessment_score = mean(score)` per mahasiswa-modul-presentasi. |
| Registrasi | `date_registration` ikut diambil. `date_unregistration` **tidak** diambil karena hanya terisi untuk mahasiswa Withdrawn (bocor label). |
| Pembersihan | `imd_band` "10-20" diseragamkan menjadi "10-20%". |
| Merge | left join dari `studentInfo` (32.593 baris). |

Membangun ulang `data/oulad_merged.csv`:

```bash
python -m src.data_loader path/ke/open+university+learning+analytics+dataset.zip
```

## Keputusan metodologis

- **Target.** Biner: Pass/Distinction = 1, Fail/Withdrawn = 0. Multi-kelas: 4 kelas asli. Pada
  multi-kelas, fairness dihitung pada hasil menguntungkan (prediksi Pass/Distinction).
- **Early Warning** membuang `avg_assessment_score`. Catatan: `total_vle_clicks` dihitung dari
  seluruh durasi presentasi; keluarkan lewat pemilih fitur di tab Preprocessing untuk skenario
  early warning yang ketat.
- **Split.** Pada Temporal Split `code_presentation` tidak dipakai sebagai fitur; pada Module
  Split `code_module` tidak dipakai sebagai fitur (modul uji tidak pernah terlihat saat latih).
- **Tanpa kebocoran preprocessing.** Imputasi, One-Hot Encoding, dan scaling berada di dalam
  `Pipeline` sehingga hanya di-fit pada data latih dan di tiap fold CV.
- **Gradient Boosting** memakai `HistGradientBoostingClassifier` (jauh lebih cepat pada ±30 ribu baris).
- **Feature importance** memakai permutation importance pada level fitur asli (berlaku untuk semua algoritma).

## Definisi metrik fairness

Ŷ = 1 berarti diprediksi lulus. Semua selisih adalah maks − min antar kelompok atribut sensitif
(definisi `between_groups` Fairlearn):

| Metrik | Rumus |
|---|---|
| DPD | max SR(g) − min SR(g), dengan SR = P(Ŷ=1 \| G=g) |
| EOD | max TPR(g) − min TPR(g), dengan TPR = P(Ŷ=1 \| Y=1, G=g) |
| EQOD | max(selisih TPR, selisih FPR), dengan FPR = P(Ŷ=1 \| Y=0, G=g) |

Banner status: **MODEL ADIL** bila DPD ≤ ambang, **TERDETEKSI BIAS ALGORITMA** bila DPD > ambang.

Metrik dihitung langsung dengan pandas dan menghasilkan nilai identik dengan
`demographic_parity_difference`, `equal_opportunity_difference`, dan
`equalized_odds_difference` milik Fairlearn. Satu perbedaan yang disengaja: kelompok tanpa
kasus positif (atau negatif) di data uji memiliki TPR (atau FPR) tidak terdefinisi dan tidak
ikut dihitung, sedangkan Fairlearn mengisinya dengan 0 sehingga disparitas kelompok kecil
terlihat lebih besar dari sebenarnya.

Grup referensi (privileged) default adalah kelompok dengan tingkat kelulusan historis tertinggi
di data latih, dan dapat diganti di tab Evaluation.

## Riwayat eksperimen

Setiap pelatihan dicatat (skenario, model, performa, serta DPD/EOD/EQOD untuk kelima atribut
sensitif) dan dapat diunduh sebagai CSV dari tab **Evaluation & Fairness Audit**, sehingga
hasil antar skenario split dapat dibandingkan langsung.
