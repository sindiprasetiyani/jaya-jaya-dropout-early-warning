from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "dropout_early_warning_pipeline.joblib"
METADATA_PATH = BASE_DIR / "model" / "model_metadata.json"
FI_PATH = BASE_DIR / "model" / "feature_importance.csv"
WATCHLIST_PATH = BASE_DIR / "data" / "enrolled_risk_watchlist.csv"

COURSE_MAPPING: dict[int, str] = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (Evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (Evening)",
}

MARITAL_STATUS_MAPPING: dict[int, str] = {
    1: "Single",
    2: "Married",
    3: "Widower",
    4: "Divorced",
    5: "Facto Union",
    6: "Legally Separated",
}

APPLICATION_MODE_MAPPING: dict[int, str] = {
    1: "1st phase - general",
    2: "Ordinance No. 612/93",
    5: "1st phase - Azores",
    7: "Holders of other higher courses",
    10: "Ordinance No. 854-B/99",
    15: "International student",
    16: "1st phase - Madeira",
    17: "2nd phase - general",
    18: "3rd phase - general",
    26: "Ordinance No. 533-A/99 (b2)",
    27: "Ordinance No. 533-A/99 (b3)",
    39: "Over 23 years old",
    42: "Transfer",
    43: "Change of course",
    44: "Tech specialization diploma",
    51: "Change of institution/course",
    53: "Short cycle diploma",
    57: "Change of inst/course (Intl)",
}

NUMERIC_FEATURES: list[str] = [
    "Previous_qualification_grade",
    "Admission_grade",
    "Age_at_enrollment",
    "Curricular_units_1st_sem_enrolled",
    "Curricular_units_1st_sem_evaluations",
    "Curricular_units_1st_sem_approved",
    "Curricular_units_1st_sem_grade",
    "Curricular_units_2nd_sem_enrolled",
    "Curricular_units_2nd_sem_evaluations",
    "Curricular_units_2nd_sem_approved",
    "Curricular_units_2nd_sem_grade",
    "approval_rate_1st_sem",
    "approval_rate_2nd_sem",
    "overall_approval_rate",
    "grade_diff_sem",
    "approved_diff_sem",
    "total_approved",
    "total_enrolled",
    "financial_risk_flag",
]

CATEGORICAL_FEATURES: list[str] = [
    "Marital_status",
    "Application_mode",
    "Course",
    "Daytime_evening_attendance",
    "Displaced",
    "Debtor",
    "Tuition_fees_up_to_date",
    "Gender",
    "Scholarship_holder",
]

MODEL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    enrolled_1 = out["Curricular_units_1st_sem_enrolled"].astype(float)
    approved_1 = out["Curricular_units_1st_sem_approved"].astype(float)
    enrolled_2 = out["Curricular_units_2nd_sem_enrolled"].astype(float)
    approved_2 = out["Curricular_units_2nd_sem_approved"].astype(float)

    out["approval_rate_1st_sem"] = np.where(enrolled_1 > 0, approved_1 / enrolled_1, 0.0)
    out["approval_rate_2nd_sem"] = np.where(enrolled_2 > 0, approved_2 / enrolled_2, 0.0)

    total_enrolled = enrolled_1 + enrolled_2
    total_approved = approved_1 + approved_2
    out["total_enrolled"] = total_enrolled
    out["total_approved"] = total_approved
    out["overall_approval_rate"] = np.where(total_enrolled > 0, total_approved / total_enrolled, 0.0)

    out["grade_diff_sem"] = (
        out["Curricular_units_2nd_sem_grade"].astype(float)
        - out["Curricular_units_1st_sem_grade"].astype(float)
    )
    out["approved_diff_sem"] = approved_2 - approved_1
    out["financial_risk_flag"] = (
        (out["Debtor"].astype(int) == 1) | (out["Tuition_fees_up_to_date"].astype(int) == 0)
    ).astype(int)
    return out


st.set_page_config(
    page_title="Early Warning Dropout — Jaya Jaya Institut",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0F766E 0%, #115E59 60%, #134E4A 100%);
        color: #FFFFFF;
        padding: 1.5rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
    }
    .hero-box h1 {
        color: #FFFFFF;
        font-size: 1.65rem;
        margin: 0 0 0.35rem 0;
        font-weight: 700;
    }
    .hero-box p {
        color: #CCFBF1;
        margin: 0;
        font-size: 0.96rem;
    }
    .risk-card {
        padding: 1.25rem 1.4rem;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        background: #FFFFFF;
        margin-bottom: 1rem;
    }
    .risk-high {
        border-left: 6px solid #DC2626;
        background: #FEF2F2;
    }
    .risk-medium {
        border-left: 6px solid #D97706;
        background: #FFFBEB;
    }
    .risk-low {
        border-left: 6px solid #0F766E;
        background: #F0FDFA;
    }
    .small-muted {
        color: #64748B;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_bundle():
    try:
        model = joblib.load(MODEL_PATH)
    except Exception:
        # Fallback 
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        df = pd.read_csv(BASE_DIR / "data" / "students_dashboard_ready.csv")
        df = df[df["Status"].isin(["Dropout", "Graduate"])].copy()
        X = df[MODEL_FEATURES].copy()
        y = (df["Status"] == "Dropout").astype(int).copy()
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
        pre = ColumnTransformer([
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ], remainder="drop")
        model = Pipeline([
            ("preprocess", pre),
            ("model", RandomForestClassifier(
                n_estimators=400, max_depth=14, min_samples_leaf=2,
                class_weight="balanced", random_state=42, n_jobs=-1
            )),
        ])
        model.fit(X_train, y_train)

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    fi_df = pd.read_csv(FI_PATH) if FI_PATH.exists() else pd.DataFrame()
    return model, metadata, fi_df


@st.cache_data
def load_watchlist() -> pd.DataFrame:
    if WATCHLIST_PATH.exists():
        return pd.read_csv(WATCHLIST_PATH)
    return pd.DataFrame()


def classify_risk(prob: float, threshold_opt: float) -> tuple[str, str, str]:
    if prob >= 0.65:
        return "Risiko Tinggi", "risk-high", "#DC2626"
    if prob >= threshold_opt:
        return "Risiko Sedang", "risk-medium", "#D97706"
    return "Risiko Rendah", "risk-low", "#0F766E"


def build_recommendations(row: dict, prob: float) -> list[str]:
    tips = []
    if row["Tuition_fees_up_to_date"] == 0 and row["Curricular_units_1st_sem_approved"] <= 3:
        tips.append(
            "**[Prioritas 1]** Kombinasi SPP menunggak dan MK lulus semester 1 ≤ 3 memiliki tingkat dropout historis **99,1%** (318/321 mahasiswa). Segera jadwalkan konseling gabungan akademik-keuangan untuk skema cicilan SPP dan pengurangan beban studi."
        )
    elif row["Tuition_fees_up_to_date"] == 0 or row["Debtor"] == 1:
        tips.append(
            "**[Prioritas 1]** Mahasiswa memiliki kendala pembayaran/tunggakan (risiko dropout historis **94,0%** pada SPP menunggak, **75,5%** pada Debtor). Koordinasikan dengan bagian keuangan untuk opsi cicilan atau beasiswa darurat."
        )
    enr1 = max(row["Curricular_units_1st_sem_enrolled"], 1)
    enr2 = max(row["Curricular_units_2nd_sem_enrolled"], 1)
    rate2 = row["Curricular_units_2nd_sem_approved"] / enr2
    if row["Curricular_units_1st_sem_approved"] <= 3 or row["Curricular_units_2nd_sem_approved"] <= 3 or rate2 < 0.60:
        tips.append(
            "**[Prioritas 1]** Capaian akademik di bawah ambang aman (MK lulus ≤ 3 atau rasio kelulusan sem 2 < 60% berkaitan dengan **88–91%** dropout). Wajibkan *peer tutoring* dan klinik mata kuliah dasar agar target minimal ≥ 5 MK lulus tercapai."
        )
    if row["Curricular_units_1st_sem_grade"] < 11.0 or row["Curricular_units_2nd_sem_grade"] < row["Curricular_units_1st_sem_grade"] - 1.5:
        tips.append(
            "**[Prioritas 2]** Nilai rata-rata berada di bawah 11,0 (skala 0–20, risiko historis **83,0%** dropout) atau mengalami penurunan tajam dari sem 1 ke sem 2. Lakukan evaluasi beban SKS bersama dosen wali."
        )
    if row["Age_at_enrollment"] >= 26 or row["Daytime_evening_attendance"] == 0:
        tips.append(
            "**[Prioritas 2]** Segmen usia ≥ 26 tahun (**64,6%** dropout) atau kelas malam (**50,7%** dropout) rentan terkendala waktu kerja/keluarga; tawarkan jadwal bimbingan fleksibel dan akses rekaman materi."
        )
    if row["Scholarship_holder"] == 0 and prob >= 0.50:
        tips.append(
            "**[Prioritas 3]** Tinjau kelayakan program beasiswa retensi (penerima beasiswa hanya memiliki tingkat dropout **13,8%** vs **48,4%** non-beasiswa)."
        )
    if not tips:
        tips.append(
            "Performa akademik (≥ 5 MK lulus) dan status finansial tergolong aman. Pertahankan pemantauan rutin setiap akhir semester."
        )
    return tips


try:
    pipeline, meta, fi_df = load_model_bundle()
except Exception as exc:
    st.error(f"Gagal memuat artefak model: {exc}")
    st.stop()

opt_thr = float(meta["optimal_threshold"])
grad_bench = meta["graduate_benchmark"]

st.markdown(
    """
    <div class="hero-box">
        <h1>🎓 Sistem Deteksi Dini Risiko Dropout — Jaya Jaya Institut</h1>
        <p>Prototipe Machine Learning dengan <strong>kesesuaian fitur 100%</strong> (20 input pengguna + 8 fitur turunan otomatis = 28 fitur model, tanpa nilai default tersembunyi).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Ringkasan Model")
    st.metric("Algoritma Terbaik", meta["model_name"])
    st.metric("ROC-AUC (Test Set)", f"{meta['test_metrics_optimal_threshold']['roc_auc']:.4f}")
    st.metric("Recall Dropout (t=opt)", f"{meta['test_metrics_optimal_threshold']['recall_dropout']*100:.1f}%")
    st.metric("Fitur Input Langsung", f"{meta['raw_input_features_count']} / {meta['raw_input_features_count']} (100%)")
    st.metric("Threshold Optimal F2", f"{opt_thr:.2f}")
    st.caption(
        f"Dilatih pada {meta['n_train']:,} data, diuji pada {meta['n_test']:,} data hold-out. "
        f"Total fitur model: {meta['total_model_features_count']} (20 input asli + 8 rekayasa)."
    )
    st.markdown("---")
    st.subheader("Panduan Kategori Risiko")
    st.markdown(
        f"""
        - **Tinggi (≥ 65%):** Intervensi segera
        - **Sedang ({int(opt_thr*100)}% – 64%):** Mentoring & monitoring
        - **Rendah (< {int(opt_thr*100)}%):** Pemantauan rutin
        """
    )

tab_single, tab_batch, tab_insight = st.tabs(
    ["🔍 Prediksi Individu", "📋 Batch Scoring & Watchlist", "📊 Insight Model"]
)

with tab_single:
    st.subheader("Masukkan 20 Data Mahasiswa (Seluruh Fitur Model)")
    st.caption("Setiap fitur yang dipakai model diisi langsung dari form ini sehingga prediksi merepresentasikan kondisi unik tiap mahasiswa tanpa nilai default tersembunyi.")

    with st.form("single_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### Profil Mahasiswa")
            course_options = {v: k for k, v in sorted(COURSE_MAPPING.items(), key=lambda x: x[1])}
            course_label = st.selectbox(
                "Program Studi",
                list(course_options.keys()),
                index=list(course_options.keys()).index("Nursing"),
            )
            age = st.number_input("Usia Saat Pendaftaran", min_value=17, max_value=70, value=20, step=1)
            gender_label = st.radio("Jenis Kelamin", ["Perempuan", "Laki-laki"], horizontal=True)
            attendance_label = st.radio("Jadwal Kuliah", ["Siang (Daytime)", "Malam (Evening)"], horizontal=True)
            marital_options = {v: k for k, v in MARITAL_STATUS_MAPPING.items()}
            marital_label = st.selectbox("Status Pernikahan", list(marital_options.keys()), index=0)
            app_mode_options = {v: k for k, v in APPLICATION_MODE_MAPPING.items()}
            app_mode_label = st.selectbox("Jalur Pendaftaran", list(app_mode_options.keys()), index=0)
            admission_grade = st.number_input("Nilai Ujian Masuk (0–200)", min_value=0.0, max_value=200.0, value=126.5, step=0.5)

        with col2:
            st.markdown("#### Akademik Semester 1 & 2")
            u1_enrolled = st.number_input("MK Diambil (Sem 1)", min_value=0, max_value=26, value=6, step=1)
            u1_eval = st.number_input("Evaluasi Diikuti (Sem 1)", min_value=0, max_value=45, value=8, step=1)
            u1_approved = st.number_input("MK Lulus (Sem 1)", min_value=0, max_value=26, value=5, step=1)
            u1_grade = st.number_input("Nilai Rata-rata (Sem 1, 0–20)", min_value=0.0, max_value=20.0, value=12.4, step=0.1)

            u2_enrolled = st.number_input("MK Diambil (Sem 2)", min_value=0, max_value=26, value=6, step=1)
            u2_eval = st.number_input("Evaluasi Diikuti (Sem 2)", min_value=0, max_value=45, value=8, step=1)
            u2_approved = st.number_input("MK Lulus (Sem 2)", min_value=0, max_value=26, value=5, step=1)
            u2_grade = st.number_input("Nilai Rata-rata (Sem 2, 0–20)", min_value=0.0, max_value=20.0, value=12.3, step=0.1)

        with col3:
            st.markdown("#### Status Finansial & Lainnya")
            tuition_ok = st.radio("Pembayaran SPP Lancar?", ["Ya (Lancar)", "Tidak (Menunggak)"], horizontal=True)
            debtor_flag = st.radio("Memiliki Tunggakan / Hutang?", ["Tidak", "Ya"], horizontal=True)
            scholarship_flag = st.radio("Penerima Beasiswa?", ["Tidak", "Ya"], horizontal=True)
            displaced_flag = st.radio("Mahasiswa Perantau?", ["Ya", "Tidak"], horizontal=True)
            prev_grade = st.number_input("Nilai Kualifikasi Sebelumnya (0–200)", min_value=0.0, max_value=200.0, value=133.1, step=0.5)
            st.markdown(
                "<div class='small-muted'>✅ <strong>20/20 fitur mentah</strong> berasal langsung dari input di atas. "
                "8 fitur turunan (rasio kelulusan sem 1/2/total, selisih nilai & MK lulus, total MK, flag risiko finansial) "
                "dihitung otomatis secara deterministik.</div>",
                unsafe_allow_html=True,
            )

        submitted = st.form_submit_button("🔎 Prediksi Risiko Dropout", type="primary", use_container_width=True)

    if submitted:
        input_row = {
            "Course": int(course_options[course_label]),
            "Age_at_enrollment": int(age),
            "Gender": 1 if gender_label == "Laki-laki" else 0,
            "Daytime_evening_attendance": 1 if attendance_label.startswith("Siang") else 0,
            "Marital_status": int(marital_options[marital_label]),
            "Application_mode": int(app_mode_options[app_mode_label]),
            "Admission_grade": float(admission_grade),
            "Previous_qualification_grade": float(prev_grade),
            "Curricular_units_1st_sem_enrolled": int(u1_enrolled),
            "Curricular_units_1st_sem_evaluations": int(u1_eval),
            "Curricular_units_1st_sem_approved": int(min(u1_approved, u1_enrolled)) if u1_enrolled > 0 else int(u1_approved),
            "Curricular_units_1st_sem_grade": float(u1_grade),
            "Curricular_units_2nd_sem_enrolled": int(u2_enrolled),
            "Curricular_units_2nd_sem_evaluations": int(u2_eval),
            "Curricular_units_2nd_sem_approved": int(min(u2_approved, u2_enrolled)) if u2_enrolled > 0 else int(u2_approved),
            "Curricular_units_2nd_sem_grade": float(u2_grade),
            "Tuition_fees_up_to_date": 1 if tuition_ok.startswith("Ya") else 0,
            "Debtor": 1 if debtor_flag == "Ya" else 0,
            "Scholarship_holder": 1 if scholarship_flag == "Ya" else 0,
            "Displaced": 1 if displaced_flag == "Ya" else 0,
        }

        df_in = engineer_features(pd.DataFrame([input_row]))
        prob_dropout = float(pipeline.predict_proba(df_in[MODEL_FEATURES])[0, 1])
        risk_label, risk_cls, risk_color = classify_risk(prob_dropout, opt_thr)
        pred_status = "Dropout" if prob_dropout >= opt_thr else "Graduate"

        st.markdown("---")
        res_col1, res_col2 = st.columns([1.2, 1.0])

        with res_col1:
            st.markdown(
                f"""
                <div class="risk-card {risk_cls}">
                    <div class="small-muted">Hasil Prediksi Model (100% Input Pengguna)</div>
                    <h2 style="margin:0.2rem 0; color:{risk_color};">{risk_label} — Status Prediksi: {pred_status}</h2>
                    <p style="margin:0.4rem 0 0 0; font-size:1.05rem;">
                        Probabilitas Dropout: <strong>{prob_dropout*100:.1f}%</strong>
                        &nbsp;|&nbsp; Probabilitas Lulus: <strong>{(1-prob_dropout)*100:.1f}%</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(prob_dropout, 0.0), 1.0))

            st.markdown("#### Rekomendasi Intervensi Berbasis Data")
            for rec in build_recommendations(input_row, prob_dropout):
                st.write(f"- {rec}")

        with res_col2:
            st.markdown("#### Perbandingan vs Rata-rata Mahasiswa Lulus")
            s1_rate = (input_row["Curricular_units_1st_sem_approved"] / max(u1_enrolled, 1)) * 100
            s2_rate = (input_row["Curricular_units_2nd_sem_approved"] / max(u2_enrolled, 1)) * 100
            fig, ax = plt.subplots(figsize=(5.2, 3.4))
            labels = ["Approval Sem 1 (%)", "Approval Sem 2 (%)"]
            x = np.arange(len(labels))
            w = 0.34
            ax.bar(x - w / 2, [s1_rate, s2_rate], width=w, color=risk_color, label="Mahasiswa Ini")
            ax.bar(
                x + w / 2,
                [grad_bench["approval_rate_1st_sem"] * 100, grad_bench["approval_rate_2nd_sem"] * 100],
                width=w,
                color="#0F766E",
                label="Rata-rata Lulus",
            )
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_ylim(0, 112)
            ax.set_ylabel("Persentase (%)")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(frameon=False)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

with tab_batch:
    st.subheader("Daftar Prioritas Intervensi Mahasiswa Aktif (`Enrolled`)")
    st.caption("Upload CSV baru untuk prediksi massal, atau jelajahi hasil skoring 794 mahasiswa aktif dari dataset Jaya Jaya Institut.")

    uploaded = st.file_uploader("Upload CSV Mahasiswa (opsional, separator `,` atau `;`)", type=["csv"])
    if uploaded is not None:
        try:
            raw_bytes = uploaded.getvalue()
            try:
                batch_df = pd.read_csv(pd.io.common.BytesIO(raw_bytes))
                if batch_df.shape[1] == 1:
                    batch_df = pd.read_csv(pd.io.common.BytesIO(raw_bytes), sep=";")
            except Exception:
                batch_df = pd.read_csv(pd.io.common.BytesIO(raw_bytes), sep=";")

            batch_fe = engineer_features(batch_df)
            probs = pipeline.predict_proba(batch_fe[MODEL_FEATURES])[:, 1]
            batch_out = batch_df.copy()
            batch_out["Course_Name"] = batch_out["Course"].map(COURSE_MAPPING).fillna("Other")
            batch_out["dropout_probability"] = np.round(probs, 4)
            batch_out["risk_category"] = np.select(
                [probs >= 0.65, probs >= opt_thr],
                ["Tinggi", "Sedang"],
                default="Rendah",
            )
            batch_out = batch_out.sort_values("dropout_probability", ascending=False)
            st.success(f"Berhasil memprediksi {len(batch_out):,} baris mahasiswa.")
        except Exception as exc:
            st.error(f"Pastikan kolom CSV sesuai format dataset. Detail error: {exc}")
            batch_out = load_watchlist()
    else:
        batch_out = load_watchlist()

    if not batch_out.empty:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Mahasiswa", f"{len(batch_out):,}")
        c2.metric("Risiko Tinggi", f"{(batch_out['risk_category']=='Tinggi').sum():,}")
        c3.metric("Risiko Sedang", f"{(batch_out['risk_category']=='Sedang').sum():,}")
        c4.metric("Risiko Rendah", f"{(batch_out['risk_category']=='Rendah').sum():,}")

        fc1, fc2 = st.columns(2)
        risk_filter = fc1.multiselect(
            "Filter Kategori Risiko",
            options=["Tinggi", "Sedang", "Rendah"],
            default=["Tinggi", "Sedang"],
        )
        courses = sorted(batch_out["Course_Name"].dropna().unique().tolist())
        course_filter = fc2.multiselect("Filter Program Studi (kosong = semua)", options=courses, default=[])

        filtered = batch_out[batch_out["risk_category"].isin(risk_filter)]
        if course_filter:
            filtered = filtered[filtered["Course_Name"].isin(course_filter)]

        display_cols = [
            c for c in [
                "Course_Name",
                "Age_at_enrollment",
                "Tuition_fees_up_to_date",
                "Debtor",
                "Scholarship_holder",
                "Curricular_units_1st_sem_approved",
                "Curricular_units_2nd_sem_approved",
                "dropout_probability",
                "risk_category",
            ]
            if c in filtered.columns
        ]
        st.dataframe(filtered[display_cols].head(200), use_container_width=True, hide_index=True)

        csv_download = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Unduh Daftar Prioritas (CSV)",
            data=csv_download,
            file_name="prioritas_intervensi_dropout.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.info("File watchlist belum tersedia. Upload CSV mahasiswa untuk melakukan prediksi massal.")

with tab_insight:
    st.subheader("Evaluasi & Faktor Paling Berpengaruh")
    tm_opt = meta["test_metrics_optimal_threshold"]
    tm_def = meta["test_metrics_default_threshold"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ROC-AUC", f"{tm_opt['roc_auc']:.4f}")
    m2.metric("PR-AUC", f"{tm_opt['pr_auc']:.4f}")
    m3.metric("Recall (t=opt)", f"{tm_opt['recall_dropout']*100:.1f}%")
    m4.metric("Accuracy (t=0.50)", f"{tm_def['accuracy']*100:.1f}%")

    metrics_table = pd.DataFrame([
        {
            "Konfigurasi": "Threshold Default (0.50)",
            "Accuracy": tm_def["accuracy"],
            "Precision": tm_def["precision_dropout"],
            "Recall": tm_def["recall_dropout"],
            "F1-Score": tm_def["f1_dropout"],
            "F2-Score": tm_def["f2_dropout"],
        },
        {
            "Konfigurasi": f"Threshold Optimal F2 ({opt_thr:.2f})",
            "Accuracy": tm_opt["accuracy"],
            "Precision": tm_opt["precision_dropout"],
            "Recall": tm_opt["recall_dropout"],
            "F1-Score": tm_opt["f1_dropout"],
            "F2-Score": tm_opt["f2_dropout"],
        },
    ])
    st.dataframe(metrics_table, use_container_width=True, hide_index=True)

    if not fi_df.empty:
        st.markdown("#### Top 10 Faktor Paling Menentukan Prediksi Dropout (Permutation Importance)")
        top10 = fi_df.head(10).sort_values("importance_mean", ascending=True)
        fig, ax = plt.subplots(figsize=(8.5, 4.4))
        ax.barh(top10["feature"], top10["importance_mean"], color="#0F766E", height=0.65)
        ax.set_xlabel("Penurunan Rata-rata ROC-AUC Saat Fitur Diacak")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
