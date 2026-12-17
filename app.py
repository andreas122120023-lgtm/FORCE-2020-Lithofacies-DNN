
# ============================================================
# LITHOFACIES AI V2
# FORCE 2020 DNN FE3 PRODUCTION
# ============================================================

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import streamlit as st
import matplotlib.pyplot as plt

from raw_preprocessing_exact import (
    raw_to_fe3_exact,
    FEATURE_NAMES
)

BASE = Path(__file__).resolve().parent

LOGS = [
    "GR", "RHOB", "NPHI", "RDEP", "DTC"
]

FEATURES = [
    f"F{i:02d}" for i in range(70)
]

UNITS = {
    "GR": "API",
    "RHOB": "g/cm3",
    "NPHI": "fraction",
    "RDEP": "ohm.m",
    "DTC": "us/ft"
}

st.set_page_config(
    page_title="Lithofacies AI V2",
    page_icon="🪨",
    layout="wide"
)

# ============================================================
# LOAD PRODUCTION ASSETS
# ============================================================

@st.cache_resource
def load_model():

    return torch.jit.load(

        str(BASE / "MODEL_FE3_PRODUCTION.pt"),

        map_location="cpu"

    ).eval()


@st.cache_data
def load_json(name):

    return json.loads(
        (BASE / name).read_text(
            encoding="utf-8"
        )
    )


@st.cache_data
def load_csv(name):

    return pd.read_csv(BASE / name)


config = load_json("MODEL_CONFIG.json")

results = load_json("PRODUCTION_RESULTS.json")

r3 = load_json(
    "EXACT_RECONSTRUCTION_REPORT.json"
)

r4 = load_json(
    "PREDICTION_PARITY_REPORT.json"
)

NAMES = np.asarray(config["class_names"])

CODES = np.asarray(config["class_codes"])

assert len(NAMES) == len(CODES) == 12

# ============================================================
# CUSTOM STYLE
# ============================================================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    div[data-testid="stMetric"] {
        background: rgba(120,130,150,0.07);
        border: 1px solid rgba(120,130,150,0.2);
        padding: 16px;
        border-radius: 12px;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ============================================================
# MODEL PREDICTION FUNCTION
# ============================================================

def predict(X):

    X = np.ascontiguousarray(
        X,
        dtype=np.float32
    )

    if X.ndim != 2 or X.shape[1] != 70:

        raise ValueError(
            "Input model harus memiliki 70 fitur."
        )

    if len(X) == 0:

        raise ValueError("Dataset kosong.")

    if not np.isfinite(X).all():

        raise ValueError(
            "Input mengandung NaN atau infinity."
        )

    model = load_model()

    outputs = []

    with torch.inference_mode():

        for i in range(0, len(X), 8192):

            p = model(

                torch.from_numpy(
                    X[i:i+8192]
                )

            ).cpu().numpy()

            outputs.append(p)

    p = np.concatenate(outputs)

    if p.shape != (len(X), 12):

        raise ValueError(
            "Dimensi output model tidak sesuai."
        )

    if not np.isfinite(p).all():

        raise ValueError(
            "Probabilitas tidak valid."
        )

    if p.min() < -1e-6 or p.max() > 1+1e-6:

        raise ValueError(
            "Probabilitas di luar rentang."
        )

    if not np.allclose(
        p.sum(axis=1),
        1.0,
        atol=1e-5,
        rtol=1e-5
    ):

        raise ValueError(
            "Probabilitas tidak ternormalisasi."
        )

    return p


# ============================================================
# WELL LOG VISUALIZATION
# ============================================================

def plot_well(data, prediction=False):

    d = data.copy()

    if "DEPTH" not in d:

        st.info("Kolom DEPTH tidak tersedia.")
        return

    if "WELL" in d:

        wells = d["WELL"].dropna().unique()

        if len(wells) == 0:
            return

        selected = st.selectbox(
            "Pilih sumur untuk visualisasi",
            wells,
            key=f"well_plot_{prediction}"
        )

        d = d[d["WELL"] == selected].copy()

    d["DEPTH"] = pd.to_numeric(
        d["DEPTH"],
        errors="coerce"
    )

    d = d.dropna(
        subset=["DEPTH"]
    ).sort_values("DEPTH")

    if d.empty:
        return

    available = [
        col for col in LOGS
        if col in d
    ]

    has_pred = (
        prediction
        and "PREDICTED_LABEL" in d
    )

    has_conf = (
        prediction
        and "CONFIDENCE" in d
    )

    tracks = (
        len(available)
        + int(has_pred)
        + int(has_conf)
    )

    if tracks == 0:

        st.info(
            "Tidak ada kurva log untuk ditampilkan."
        )

        return

    fig, axes = plt.subplots(

        1,
        tracks,
        figsize=(max(5, tracks * 2.2), 9),
        sharey=True,
        squeeze=False

    )

    axes = axes.ravel()

    depth = d["DEPTH"].to_numpy()

    colors = [
        "forestgreen",
        "firebrick",
        "royalblue",
        "darkorange",
        "purple"
    ]

    for i, col in enumerate(available):

        values = pd.to_numeric(
            d[col],
            errors="coerce"
        )

        if col == "RDEP":

            values = values.where(values > 0)

        ax = axes[i]

        # Do not connect separate depth segments.

        if "SEGMENT_ID" in d:

            for _, seg in d.groupby(
                "SEGMENT_ID",
                sort=False
            ):

                ax.plot(
                    values.loc[seg.index],
                    seg["DEPTH"],
                    color=colors[i],
                    linewidth=0.8
                )

        else:

            ax.scatter(
                values,
                depth,
                color=colors[i],
                s=1
            )

        ax.set_title(
            f"{col}\n({UNITS[col]})",
            fontsize=10
        )

        ax.grid(
            True,
            alpha=0.2
        )

        if col == "RDEP":

            if (values > 0).any():

                ax.set_xscale("log")

    idx = len(available)

    if has_pred:

        ax = axes[idx]

        ax.scatter(

            np.zeros(len(d)),

            depth,

            c=d["PREDICTED_LABEL"],

            cmap="tab20",

            vmin=0,

            vmax=11,

            marker="s",

            s=8

        )

        ax.set_xlim(-0.5, 0.5)
        ax.set_xticks([])
        ax.set_title("Lithofacies")

        idx += 1

    if has_conf:

        ax = axes[idx]

        ax.scatter(

            d["CONFIDENCE"],

            depth,

            color="black",

            s=2

        )

        ax.set_xlim(0, 1)

        ax.set_title("Confidence")

        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Depth (m)")

    # Shared y-axis: invert only once.

    axes[0].invert_yaxis()

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    if has_pred:

        cmap = plt.get_cmap("tab20")

        legend_fig, legend_ax = plt.subplots(
            figsize=(10, 2)
        )

        legend_ax.axis("off")

        handles = [

            plt.Line2D(
                [0], [0],
                marker="s",
                linestyle="",
                color=cmap(i / 11),
                label=str(NAMES[i])
            )

            for i in range(12)

        ]

        legend_ax.legend(
            handles=handles,
            loc="center",
            ncol=3,
            fontsize=8,
            frameon=False
        )

        st.pyplot(legend_fig)

        plt.close(legend_fig)


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("Lithofacies AI V2")

st.sidebar.caption(
    "FORCE 2020 | DNN Ensemble"
)

page = st.sidebar.radio(

    "Navigasi",

    [

        "Dashboard",

        "Exploratory Data Analysis",

        "Preprocessing",

        "Arsitektur DNN",

        "Evaluasi Model",

        "Prediksi Litofasies",

        "Panduan"

    ]

)

st.sidebar.divider()

st.sidebar.success(
    "Historical numerical parity: 100%"
)

st.sidebar.success(
    "Prediction parity: 100%"
)

st.sidebar.caption(
    "CPU inference | 70 internal features"
)

# ============================================================
# PAGE 1 - DASHBOARD
# ============================================================

if page == "Dashboard":

    st.title("Lithofacies Prediction System")

    st.subheader(
        "Deep Neural Network - FORCE 2020"
    )

    st.caption(
        "FE3 Extended Multiscale Ensemble"
    )

    a, b, c = st.columns(3)

    a.metric(

        "Validation Accuracy",

        f"{results['VALIDATION_ACCURACY']:.2f}%"

    )

    b.metric(

        "Testing Accuracy",

        f"{results['TEST_ACCURACY']:.2f}%"

    )

    c.metric(
        "Lithofacies Classes",
        12
    )

    a, b, c = st.columns(3)

    a.metric("Raw Input Logs", 5)

    b.metric("Internal Features", 70)

    c.metric("DNN Ensemble", 10)

    st.success(

        "Aplikasi mendukung raw well log "
        "dan fitur FE3 historis."

    )

    st.markdown("""
    ### Alur sistem

    Raw Well Log → Cleaning → Segmentasi Depth
    → FE3 → Standard Scaling → DNN Ensemble
    → Prediksi Litofasies

    ### Parameter input

    - Gamma Ray (GR)
    - Bulk Density (RHOB)
    - Neutron Porosity (NPHI)
    - Deep Resistivity (RDEP)
    - Sonic Compressional (DTC)

    DEPTH digunakan sebagai koordinat kedalaman.
    """)

    st.subheader("Daftar kelas litologi")

    st.dataframe(

        pd.DataFrame({

            "CLASS_INDEX": range(12),

            "CLASS_CODE": CODES,

            "LITHOFACIES": NAMES

        }),

        hide_index=True,

        use_container_width=True

    )

# ============================================================
# PAGE 2 - EDA
# ============================================================

elif page == "Exploratory Data Analysis":

    st.title("Exploratory Data Analysis")

    st.caption(
        "EDA pada contoh raw well log historis."
    )

    d = load_csv(
        "SAMPLE_RAW_WELL_LOG.csv"
    ).copy()

    st.metric("Total Raw Samples", len(d))

    st.subheader("Preview Dataset")

    # Preview only: never modify raw data or inference pipeline.
    numeric_preview = d[["DEPTH", *LOGS]].apply(
        pd.to_numeric, errors="coerce"
    ).replace([np.inf, -np.inf, -999.25, -999, -9999], np.nan)
    complete_mask = numeric_preview.notna().all(axis=1)
    complete = d.loc[complete_mask]
    incomplete = d.loc[~complete_mask]

    a, b, c = st.columns(3)
    a.metric("Total Dataset", f"{len(d):,}")
    b.metric("Complete Data", f"{len(complete):,}")
    c.metric("Incomplete Data", f"{len(incomplete):,}")

    preview = st.radio(
        "Pilih tampilan dataset",
        ["Complete Data", "Raw Data", "Missing Data"],
        horizontal=True,
        key="eda_preview_mode"
    )
    display_data = {
        "Complete Data": complete,
        "Raw Data": d,
        "Missing Data": incomplete
    }[preview]
    st.dataframe(display_data, use_container_width=True, height=450)
    st.caption(f"Jumlah baris: {len(display_data):,}. Complete Data berarti seluruh log dan DEPTH tersedia; bukan hasil preprocessing final.")
    if not complete.empty:
        st.caption(f"Kedalaman pertama dengan data lengkap: {numeric_preview.loc[complete_mask, 'DEPTH'].min():,.4f} m")
    st.info("Raw Data tetap mempertahankan nilai kosong. Grafik EDA di bawah tetap menggunakan data raw historis.")

    st.subheader("Statistik Deskriptif")

    numeric = d[LOGS].apply(
        pd.to_numeric,
        errors="coerce"
    )

    st.dataframe(
        numeric.describe().T
    )

    st.subheader("Missing Value")

    missing = numeric.isna().sum()

    st.bar_chart(missing)

    st.subheader("Distribusi Parameter")

    parameter = st.selectbox(
        "Pilih parameter",
        LOGS
    )

    values = numeric[parameter].replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    fig, ax = plt.subplots(
        figsize=(8, 4)
    )

    ax.hist(
        values,
        bins=50,
        edgecolor="white"
    )

    ax.set_xlabel(parameter)
    ax.set_ylabel("Frequency")

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("Korelasi Well Log")

    corr = numeric.corr()

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    im = ax.imshow(
        corr,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(range(5))
    ax.set_yticks(range(5))

    ax.set_xticklabels(LOGS)
    ax.set_yticklabels(LOGS)

    for i in range(5):

        for j in range(5):

            ax.text(
                j, i,
                f"{corr.iloc[i,j]:.2f}",
                ha="center",
                va="center"
            )

    fig.colorbar(im, ax=ax)

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("Well Log Tracks")

    plot_well(d)

# ============================================================
# PAGE 3 - PREPROCESSING
# ============================================================

elif page == "Preprocessing":

    st.title("Automatic Preprocessing")

    st.markdown("""
    ### Tahapan preprocessing

    1. Validasi kolom dan konversi numerik.
    2. Identifikasi missing value dan sentinel.
    3. Median depth step masing-masing sumur.
    4. Seleksi kelengkapan dan validitas log.
    5. Penghapusan duplicate depth.
    6. Transformasi log10 resistivity.
    7. Segmentasi kedalaman dengan gap factor 1.5.
    8. Rolling mean dan rolling standard deviation.
    9. Gradient terhadap kedalaman.
    10. Standard scaling menggunakan scaler historis.
    """)

    st.subheader("Rolling Windows")

    columns = st.columns(6)

    for col, window in zip(
        columns,
        [5, 11, 21, 31, 51, 101]
    ):

        col.metric(
            "Window",
            window
        )

    st.subheader("Feature Engineering")

    st.dataframe(

        pd.DataFrame({

            "FEATURE_CODE": FEATURES,

            "FEATURE_NAME": FEATURE_NAMES

        }),

        use_container_width=True,

        hide_index=True

    )

    a, b, c = st.columns(3)

    a.metric(
        "Historical Samples",
        f"{r3['samples']:,}"
    )

    b.metric(
        "Matching Features",
        f"{r3['matching_features']}/70"
    )

    c.metric(
        "Numerical Parity",
        f"{r3['matching_values_percent']:.2f}%"
    )

    st.success(
        "Preprocessing historis berhasil "
        "direproduksi pada data training."
    )

# ============================================================
# PAGE 4 - DNN ARCHITECTURE
# ============================================================

elif page == "Arsitektur DNN":

    st.title("Arsitektur Deep Neural Network")

    a, b, c = st.columns(3)

    a.metric("Input Features", 70)

    b.metric("Ensemble Models", 10)

    c.metric("Output Classes", 12)

    st.markdown("""
    ### Production architecture

    - Input: 70 fitur FE3 terstandardisasi.
    - Model: ensemble DNN production.
    - Output: probabilitas 12 kelas litologi.
    - Prediksi: kelas dengan probabilitas tertinggi.
    - Confidence: probabilitas maksimum.

    Model production menggunakan TorchScript
    dan dijalankan melalui CPU.
    """)

    st.subheader("Konfigurasi Model Historis")

    st.json(config)

    with st.expander("TorchScript Model Structure"):

        st.code(
            str(load_model()),
            language="text"
        )

# ============================================================
# PAGE 5 - MODEL EVALUATION
# ============================================================

elif page == "Evaluasi Model":

    st.title("Evaluasi Model")

    a, b = st.columns(2)

    a.metric(

        "Validation Accuracy",

        f"{results['VALIDATION_ACCURACY']:.2f}%"

    )

    b.metric(

        "Testing Accuracy",

        f"{results['TEST_ACCURACY']:.2f}%"

    )

    st.subheader("Historical Production Results")

    st.json(results)

    st.subheader("Prediction Parity")

    a, b, c = st.columns(3)

    a.metric(

        "Class Agreement",

        f"{r4['class_agreement_percent']:.2f}%"

    )

    b.metric(

        "Different Predictions",

        r4["different_predictions"]

    )

    c.metric(

        "Probability MAE",

        f"{r4['probability_mae']:.8f}"

    )

    st.info(

        "Prediction parity bukan accuracy model. "
        "Pengujian ini mengukur kesamaan output "
        "pipeline historis dan pipeline rekonstruksi."

    )

    with st.expander("Full Prediction Parity Report"):

        st.json(r4)

# ============================================================
# PAGE 6 - LITHOFACIES PREDICTION
# ============================================================

elif page == "Prediksi Litofasies":

    st.title("Prediksi Litofasies Otomatis")

    st.info(

        "Upload lima parameter well log asli. "
        "70 fitur FE3 dibentuk otomatis oleh sistem."

    )

    mode = st.radio(

        "Sumber data",

        [

            "Upload Raw Well Log",

            "Data Contoh Raw",

            "Upload CSV FE3",

            "Data Contoh FE3"

        ]

    )

    raw_mode = mode in [

        "Upload Raw Well Log",

        "Data Contoh Raw"

    ]

    if mode.startswith("Upload"):

        uploaded = st.file_uploader(

            "Upload CSV",

            type=["csv"],

            key=mode

        )

        if uploaded is None:

            st.stop()

        try:

            d = pd.read_csv(uploaded)

        except Exception as e:

            st.error(f"CSV tidak dapat dibaca: {e}")

            st.stop()

    elif mode == "Data Contoh Raw":

        d = load_csv(
            "SAMPLE_RAW_WELL_LOG.csv"
        ).copy()

    else:

        d = load_csv(
            "SAMPLE_FE3_INPUT.csv"
        ).copy()

    d.columns = [

        str(c).strip().upper()

        for c in d.columns

    ]

    if d.columns.duplicated().any():

        st.error("Nama kolom duplikat.")

        st.stop()

    if d.empty:

        st.error("Dataset kosong.")

        st.stop()

    required = (

        ["DEPTH", *LOGS]

        if raw_mode

        else FEATURES

    )

    missing = [

        col for col in required

        if col not in d

    ]

    if missing:

        st.error(

            "Kolom wajib tidak tersedia: "

            + ", ".join(missing)

        )

        st.stop()

    if raw_mode:

        st.warning(

            "Pastikan satuan sesuai training: "
            "DEPTH (m), GR (API), RHOB (g/cm3), "
            "NPHI (fraksi), RDEP (ohm.m), "
            "DTC (us/ft)."

        )

        confirmed = st.checkbox(

            "Satuan log sudah sesuai dan setiap "
            "sumur memiliki identitas WELL yang benar.",

            value=(mode == "Data Contoh Raw")

        )

        if not confirmed:

            st.stop()

        if "WELL" in d:

            invalid = (

                d["WELL"].isna()

                | d["WELL"].astype(str)
                .str.strip().eq("")

            )

            if invalid.any():

                st.error(
                    "Identitas WELL tidak boleh kosong."
                )

                st.stop()

    else:

        confirmed = st.checkbox(

            "Fitur FE3 telah menggunakan "
            "scaler historis.",

            value=(mode == "Data Contoh FE3")

        )

        if not confirmed:

            st.stop()

    st.subheader("Preview Input")

    preview_cols = [

        col for col in

        ["WELL", "DEPTH", *LOGS]

        if col in d

    ]

    if not preview_cols:

        preview_cols = FEATURES[:10]

    if raw_mode:
        preview_numeric = d[["DEPTH", *LOGS]].apply(
            pd.to_numeric, errors="coerce"
        ).replace([np.inf, -np.inf, -999.25, -999, -9999], np.nan)
        preview_mask = preview_numeric.notna().all(axis=1)
        preview_mode = st.radio(
            "Tampilan input", ["Complete Data", "Raw Data", "Missing Data"],
            horizontal=True, key="prediction_preview_mode"
        )
        preview_data = {"Complete Data": d.loc[preview_mask], "Raw Data": d,
                        "Missing Data": d.loc[~preview_mask]}[preview_mode]
        st.caption(f"Preview: {len(preview_data):,} baris. Prediksi tetap menggunakan seluruh input raw melalui preprocessing historis.")
    else:
        preview_data = d
    st.dataframe(preview_data[preview_cols], use_container_width=True, height=450)

    st.metric(
        "Input Samples",
        len(d)
    )

    data_key = hashlib.sha256(

        (

            mode

            + d.to_csv(index=False)

        ).encode()

    ).hexdigest()

    if st.button(

        "Jalankan Prediksi Litofasies",

        type="primary"

    ):

        st.session_state.pop(
            "prediction_v2",
            None
        )

        try:

            with st.spinner(

                "Preprocessing dan inferensi DNN..."

            ):

                if raw_mode:

                    prepared, qc, segments = (

                        raw_to_fe3_exact(

                            d,

                            scaler_path=BASE
                            / "standard_scaler.npz"

                        )

                    )

                else:

                    prepared = d.copy()

                    qc = None

                    segments = None

                X = prepared[FEATURES].apply(

                    pd.to_numeric,

                    errors="coerce"

                ).to_numpy(dtype=np.float32)

                p = predict(X)

                pred = p.argmax(axis=1)

                output_cols = [

                    col for col in

                    [

                        "WELL",

                        "DEPTH",

                        *LOGS,

                        "SEGMENT_ID",

                        "ACTUAL_LABEL"

                    ]

                    if col in prepared

                ]

                result = prepared[
                    output_cols
                ].copy()

                result["PREDICTED_LABEL"] = pred

                result["PREDICTED_CODE"] = CODES[pred]

                result["PREDICTED_LITHOFACIES"] = (

                    NAMES[pred]

                )

                result["CONFIDENCE"] = p.max(axis=1)

                for i in range(12):

                    result[f"PROB_CLASS_{i:02d}"] = (

                        p[:, i]

                    )

                st.session_state["prediction_v2"] = {

                    "key": data_key,

                    "result": result,

                    "qc": qc,

                    "segments": segments,

                    "input_rows": len(d)

                }

        except Exception as e:

            st.error(f"Prediksi gagal: {e}")

            st.stop()

    state = st.session_state.get(
        "prediction_v2"
    )

    if state is None:

        st.stop()

    if state["key"] != data_key:

        st.stop()

    result = state["result"]

    qc = state["qc"]

    segments = state["segments"]

    st.success(
        "Prediksi litofasies berhasil."
    )

    a, b, c, e = st.columns(4)

    a.metric(

        "Predicted Samples",

        len(result)

    )

    b.metric(

        "Removed Samples",

        state["input_rows"] - len(result)

    )

    c.metric(

        "Mean Confidence",

        f"{result['CONFIDENCE'].mean():.2%}"

    )

    e.metric(

        "Detected Classes",

        result["PREDICTED_LABEL"].nunique()

    )

    if qc is not None:

        if len(result) < state["input_rows"]:

            st.warning(

                "Sebagian baris tidak valid "
                "dan tidak diprediksi."

            )

        with st.expander("Cleaning Report"):

            st.dataframe(qc)

            st.download_button(

                "Download Cleaning Report",

                qc.to_csv(index=False),

                "cleaning_report.csv",

                mime="text/csv"

            )

        with st.expander("Depth Segmentation Report"):

            st.dataframe(segments)

    st.subheader("Hasil Prediksi")

    visible = [

        col for col in result.columns

        if not col.startswith("PROB_CLASS_")

    ]

    st.dataframe(

        result[visible],

        use_container_width=True

    )

    st.subheader("Lithofacies Distribution")

    distribution = (

        result["PREDICTED_LITHOFACIES"]

        .value_counts()

    )

    st.bar_chart(distribution)

    st.subheader("Confidence Distribution")

    fig, ax = plt.subplots(
        figsize=(8, 4)
    )

    ax.hist(

        result["CONFIDENCE"],

        bins=np.linspace(0, 1, 21),

        edgecolor="white"

    )

    ax.set_xlabel("Confidence")
    ax.set_ylabel("Frequency")

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("Well Log & Lithofacies Tracks")

    plot_well(
        result,
        prediction=True
    )

    st.caption(

        "Confidence merupakan probabilitas maksimum "
        "model, bukan jaminan prediksi benar."

    )

    st.download_button(

        "Download Prediction CSV",

        result.to_csv(index=False),

        "lithofacies_prediction.csv",

        mime="text/csv",

        type="primary"

    )

# ============================================================
# PAGE 7 - USER GUIDE
# ============================================================

elif page == "Panduan":

    st.title("Panduan Penggunaan")

    st.markdown("""
    ### Prediksi menggunakan raw well log

    1. Pilih menu Prediksi Litofasies.
    2. Pilih Upload Raw Well Log.
    3. Upload file CSV.
    4. Pastikan satuan parameter sesuai.
    5. Jalankan Prediksi Litofasies.
    6. Periksa hasil cleaning dan visualisasi.
    7. Download Prediction CSV.

    ### Format input wajib

    DEPTH, GR, RHOB, NPHI, RDEP, DTC.

    WELL wajib digunakan jika terdapat
    beberapa sumur dalam satu file.

    ### Batasan aplikasi

    - Semua lima parameter log wajib tersedia.
    - Baris tidak valid tidak diprediksi.
    - Gunakan interval log yang cukup lengkap.
    - Interval terpotong dapat mengubah fitur rolling.
    - Model tidak dilatih ulang pada data upload.
    - Generalisasi pada sumur baru tidak dijamin
      oleh numerical parity maupun prediction parity.
    - Confidence bukan probabilitas kebenaran
      yang telah terkalibrasi.
    """)

    st.subheader("Template Input")

    template = pd.DataFrame(

        columns=["WELL", "DEPTH", *LOGS]

    )

    st.download_button(

        "Download Template CSV",

        template.to_csv(index=False),

        "template_raw_well_log.csv",

        mime="text/csv"

    )

    st.download_button(

        "Download Contoh Raw Well Log",

        (BASE / "SAMPLE_RAW_WELL_LOG.csv").read_bytes(),

        "SAMPLE_RAW_WELL_LOG.csv",

        mime="text/csv"

    )

    st.download_button(

        "Download Contoh FE3",

        (BASE / "SAMPLE_FE3_INPUT.csv").read_bytes(),

        "SAMPLE_FE3_INPUT.csv",

        mime="text/csv"

    )
