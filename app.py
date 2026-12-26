import io
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from components import (
    load_css,
    render_card_title,
    render_metric_card,
    render_page_header,
    render_sentiment_result,
    render_sidebar_brand,
    render_sidebar_status,
    render_spacer,
)
from preprocessing import bersihkan_teks

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "ulasan_kafe.csv"
MODEL_PATH = BASE_DIR / "model" / "svm_sentimen_kafe.joblib"
CSS_PATH = BASE_DIR / "style.css"

LABEL_ORDER = ["Positif", "Netral", "Negatif"]
WARNA_BAR = {"Positif": "#4B5563", "Netral": "#8D96A3", "Negatif": "#C3C9D1"}
MENU_LIST = [
    "1. Uji Prediksi",
    "2. Lab Parameter",
    "3. Insight & Data",
]

st.set_page_config(
    page_title="SVM Ulasan Kafe — Analisis Sentimen",
    layout="wide",
    initial_sidebar_state="expanded",
)

if CSS_PATH.exists():
    load_css(CSS_PATH)
else:
    st.warning("File `style.css` tidak ditemukan di folder yang sama dengan `app.py`.")


def baca_csv_fleksibel(sumber) -> pd.DataFrame:
    """Membaca CSV dengan dukungan UTF-8/BOM, Latin-1, serta pemisah koma atau titik koma."""
    raw = sumber.getvalue() if hasattr(sumber, "getvalue") else Path(sumber).read_bytes()
    if not raw.strip():
        return pd.DataFrame()

    last_err = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            teks = raw.decode(enc)
        except UnicodeDecodeError as exc:
            last_err = exc
            continue

        # Coba pemisah koma dulu; jika gagal parse atau tergabung 1 kolom dengan ';', coba ';'
        try:
            df_coba = pd.read_csv(io.StringIO(teks), sep=",")
            kolom_norm = [str(c).strip().lower() for c in df_coba.columns]
            if len(kolom_norm) == 1 and ";" in kolom_norm[0]:
                df_coba = pd.read_csv(io.StringIO(teks), sep=";")
            df_coba.columns = [str(c).strip() for c in df_coba.columns]
            return df_coba
        except Exception as exc_comma:
            try:
                df_coba = pd.read_csv(io.StringIO(teks), sep=";")
                df_coba.columns = [str(c).strip() for c in df_coba.columns]
                return df_coba
            except Exception:
                last_err = exc_comma

    raise ValueError(f"File CSV tidak dapat dibaca: {last_err}")


def cari_kolom(df_in: pd.DataFrame, target: str) -> str | None:
    """Mencari nama kolom tanpa sensitif huruf besar/kecil."""
    target_low = target.lower()
    for col in df_in.columns:
        if str(col).strip().lower() == target_low:
            return col
    return None


def ambil_vectorizer_dasar(pipeline) -> TfidfVectorizer:
    """Menyamakan konfigurasi TF-IDF halaman Lab & Insight dengan model terlatih."""
    if isinstance(pipeline, Pipeline):
        for _, step in pipeline.steps:
            if isinstance(step, TfidfVectorizer):
                return clone(step)
    return TfidfVectorizer(ngram_range=(1, 2), min_df=1)


@st.cache_data
def muat_dataset(data_mtime: float) -> pd.DataFrame:
    df_raw = baca_csv_fleksibel(DATA_PATH)
    col_ulasan = cari_kolom(df_raw, "ulasan")
    col_label = cari_kolom(df_raw, "label")
    if col_ulasan is None or col_label is None:
        raise ValueError("File `data/ulasan_kafe.csv` wajib memiliki kolom `ulasan` dan `label`.")

    df_out = df_raw.rename(columns={col_ulasan: "ulasan", col_label: "label"}).copy()
    df_out["ulasan"] = df_out["ulasan"].fillna("").astype(str).str.strip()
    df_out["label"] = df_out["label"].fillna("").astype(str).str.strip()
    df_out["teks_bersih"] = df_out["ulasan"].apply(bersihkan_teks)
    return df_out


@st.cache_resource
def muat_model(model_mtime: float):
    return joblib.load(MODEL_PATH)


def jalankan_prediksi_satuan(pipeline, teks: str):
    teks_bersih = bersihkan_teks(teks)
    if not teks_bersih:
        return None
    pred = pipeline.predict([teks_bersih])[0]
    proba = pipeline.predict_proba([teks_bersih])[0]
    peta = {k: float(proba[i]) for i, k in enumerate(pipeline.classes_)}
    return {
        "pred": pred,
        "teks_bersih": teks_bersih,
        "proba": {k: peta.get(k, 0.0) for k in LABEL_ORDER},
    }


def jalankan_prediksi_massal(pipeline, seri_ulasan: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Menjalankan prediksi batch sambil melewati baris kosong atau simbol saja."""
    ulasan_asli = seri_ulasan.fillna("").astype(str)
    teks_bersih = ulasan_asli.apply(bersihkan_teks)
    mask_valid = teks_bersih.str.strip() != ""

    pred_list = ["-"] * len(ulasan_asli)
    yakin_list = ["-"] * len(ulasan_asli)

    if mask_valid.any():
        posisi_valid = np.flatnonzero(mask_valid.to_numpy())
        teks_valid = teks_bersih.iloc[posisi_valid]
        pred_valid = pipeline.predict(teks_valid)
        proba_valid = pipeline.predict_proba(teks_valid).max(axis=1)

        for idx_arr, pred_item, proba_item in zip(posisi_valid, pred_valid, proba_valid):
            pred_list[idx_arr] = pred_item
            yakin_list[idx_arr] = f"{proba_item * 100:.1f}%"

    df_hasil = pd.DataFrame({
        "Ulasan": ulasan_asli,
        "Prediksi": pred_list,
        "Keyakinan": yakin_list,
    })
    ringkasan = (
        df_hasil.loc[df_hasil["Prediksi"].isin(LABEL_ORDER), "Prediksi"]
        .value_counts()
        .reindex(LABEL_ORDER, fill_value=0)
    )
    return df_hasil, ringkasan


def render_chart_ringkasan(counts: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(3.2, 2.05))
    vals = [int(counts.get(k, 0)) for k in LABEL_ORDER]
    colors = [WARNA_BAR[k] for k in LABEL_ORDER]
    ax.bar(LABEL_ORDER, vals, color=colors, width=0.58)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9CA3AF")
    ax.spines["bottom"].set_color("#9CA3AF")
    ax.tick_params(axis="x", colors="#374151", labelsize=8)
    ax.tick_params(axis="y", left=False, labelleft=False)
    ymax = max(vals) if max(vals) > 0 else 1
    ax.set_ylim(0, ymax * 1.25)
    for i, v in enumerate(vals):
        if v > 0:
            ax.text(i, v + ymax * 0.04, str(v), ha="center", va="bottom", fontsize=8, color="#1F2937")
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    fig.subplots_adjust(left=0.06, right=0.96, top=0.90, bottom=0.18)
    st.pyplot(fig)
    plt.close(fig)


if not DATA_PATH.exists():
    st.error("File dataset `data/ulasan_kafe.csv` belum ditemukan.")
    st.stop()

if not MODEL_PATH.exists():
    st.error("File model belum ditemukan. Jalankan `python train.py` terlebih dahulu di terminal.")
    st.stop()

data_mtime = DATA_PATH.stat().st_mtime
model_mtime = MODEL_PATH.stat().st_mtime

try:
    df = muat_dataset(data_mtime)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

bundle = muat_model(model_mtime)
pipeline = bundle["pipeline"]

if "halaman" not in st.session_state:
    st.session_state["halaman"] = MENU_LIST[0]

# --- SIDEBAR ---
with st.sidebar:
    render_sidebar_brand("SVM Ulasan Kafe", "Analisis Sentimen")

    for menu in MENU_LIST:
        tipe = "primary" if st.session_state["halaman"] == menu else "secondary"
        if st.button(menu, key=f"nav_{menu}", type=tipe):
            st.session_state["halaman"] = menu
            st.rerun()

    render_sidebar_status("SVC", len(df))

halaman = st.session_state["halaman"]

# --- HALAMAN 1: UJI PREDIKSI ---
if halaman == "1. Uji Prediksi":
    render_page_header(
        "Uji Prediksi Sentimen",
        "Analisis sentimen ulasan kafe secara satuan maupun massal",
    )

    col_kiri, col_kanan = st.columns(2, gap="medium")

    with col_kiri:
        with st.container(border=True, height=360):
            render_card_title("Prediksi Satuan")
            input_teks = st.text_area(
                "Masukkan ulasan kafe",
                value="Kopinya enak dan wifinya kencang, tapi parkirannya agak sempit.",
                height=155,
            )
            _, c_btn = st.columns([2.2, 1.3])
            with c_btn:
                klik_analisis = st.button("Analisis Sentimen", type="primary")

    if (
        "hasil_satuan" not in st.session_state
        or st.session_state.get("hasil_model_mtime") != model_mtime
    ):
        st.session_state["hasil_satuan"] = jalankan_prediksi_satuan(pipeline, input_teks)
        st.session_state["hasil_model_mtime"] = model_mtime

    if klik_analisis:
        if not input_teks.strip():
            st.warning("Isi dulu teks ulasannya sebelum dianalisis.")
        else:
            hasil_baru = jalankan_prediksi_satuan(pipeline, input_teks)
            if hasil_baru is None:
                st.warning("Teks tidak memiliki kata bermakna setelah preprocessing.")
            else:
                st.session_state["hasil_satuan"] = hasil_baru
                st.session_state["hasil_model_mtime"] = model_mtime

    with col_kanan:
        with st.container(border=True, height=360):
            render_card_title("Hasil Analisis")
            hasil = st.session_state["hasil_satuan"]
            if hasil is not None:
                render_sentiment_result(
                    pred=hasil["pred"],
                    teks_bersih=hasil["teks_bersih"],
                    proba=hasil["proba"],
                    label_order=LABEL_ORDER,
                    warna_bar=WARNA_BAR,
                )
            else:
                st.caption("Masukkan ulasan di kartu sebelah kiri lalu klik Analisis Sentimen.")

    render_spacer(0.75)
    with st.container(border=True):
        render_card_title("Prediksi Massal (Upload CSV)")
        c_up, c_tbl, c_bar = st.columns([1.25, 2.0, 1.05], gap="medium")

        df_hasil = None
        ringkasan = pd.Series({k: 0 for k in LABEL_ORDER})

        with c_up:
            file_csv = st.file_uploader("Unggah file CSV (kolom wajib: ulasan)", type=["csv"])

        if file_csv is not None:
            try:
                df_up = baca_csv_fleksibel(file_csv)
            except ValueError as exc:
                c_tbl.error(str(exc))
                df_up = None

            if df_up is not None:
                col_ulasan_up = cari_kolom(df_up, "ulasan")
                if col_ulasan_up is None:
                    c_tbl.error("Kolom `ulasan` tidak ditemukan di file CSV.")
                elif len(df_up) == 0:
                    c_tbl.warning("File CSV kosong.")
                else:
                    df_hasil, ringkasan = jalankan_prediksi_massal(pipeline, df_up[col_ulasan_up])
                    jumlah_dilewati = int((df_hasil["Prediksi"] == "-").sum())
                    if jumlah_dilewati > 0:
                        c_tbl.caption(
                            f"{jumlah_dilewati} baris kosong/tanpa kata bermakna dilewati (ditandai `-`)."
                        )

        with c_tbl:
            if df_hasil is not None:
                st.dataframe(df_hasil, hide_index=True, height=195)
            else:
                st.dataframe(
                    pd.DataFrame(columns=["Ulasan", "Prediksi", "Keyakinan"]),
                    hide_index=True,
                    height=135,
                )
                st.caption("Unggah file `.csv` berisi kolom `ulasan` untuk melihat tabel prediksi.")

        with c_bar:
            render_chart_ringkasan(ringkasan)
            csv_bytes = df_hasil.to_csv(index=False).encode("utf-8-sig") if df_hasil is not None else b""
            st.download_button(
                "Unduh CSV",
                data=csv_bytes,
                file_name="hasil_prediksi_ulasan.csv",
                mime="text/csv",
                disabled=(df_hasil is None),
            )

# --- HALAMAN 2: LAB PARAMETER SVM ---
elif halaman == "2. Lab Parameter":
    render_page_header(
        "Lab Parameter SVM",
        "Eksperimen pengaruh kernel, parameter C, dan gamma terhadap performa model",
    )

    with st.container(border=True):
        render_card_title("Kontrol Eksperimen")
        k1, k2, k3 = st.columns(3, gap="medium")
        kernel = k1.selectbox("Jenis Kernel", ["linear", "rbf"], index=0)
        c_val = k2.select_slider(
            "Parameter C (Toleran - Ketat)",
            options=[0.1, 0.5, 1.0, 5.0, 10.0, 50.0],
            value=1.0,
        )
        gamma_val = k3.selectbox(
            "Gamma (khusus RBF)",
            ["scale", "auto", 0.1, 1.0, 10.0],
            index=0,
            disabled=(kernel != "rbf"),
        )
        if kernel != "rbf":
            k3.caption("Aktif saat menggunakan kernel `rbf`.")

    df_eval = df[(df["teks_bersih"].str.strip() != "") & (df["label"].isin(LABEL_ORDER))].copy()
    sebaran_kelas = df_eval["label"].value_counts()
    if len(sebaran_kelas) < 2 or int(sebaran_kelas.min()) < 2:
        st.error("Dataset memerlukan minimal 2 kelas dengan masing-masing minimal 2 ulasan valid.")
        st.stop()

    X_train, X_test, y_train, y_test = train_test_split(
        df_eval["teks_bersih"],
        df_eval["label"],
        test_size=0.2,
        random_state=42,
        stratify=df_eval["label"],
    )

    vec = ambil_vectorizer_dasar(pipeline)
    X_train_tfidf = vec.fit_transform(X_train)
    X_test_tfidf = vec.transform(X_test)

    svm_exp = SVC(kernel=kernel, C=c_val, gamma=gamma_val, random_state=42)
    svm_exp.fit(X_train_tfidf, y_train)
    y_pred = svm_exp.predict(X_test_tfidf)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    benar = int((y_pred == y_test).sum())
    rincian_sv = " | ".join(
        f"{k[:3]}: {int(n)}" for k, n in zip(svm_exp.classes_, svm_exp.n_support_)
    )

    render_spacer(0.6)
    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        with st.container(border=True):
            render_metric_card("Akurasi Uji", f"{acc:.1%}", f"{benar} dari {len(y_test)} data uji benar")
    with m2:
        with st.container(border=True):
            render_metric_card("Macro F1-Score", f"{f1:.1%}", "Rata-rata 3 kelas")
    with m3:
        with st.container(border=True):
            render_metric_card(
                "Support Vectors",
                f"{int(svm_exp.support_.shape[0])} / {len(X_train)}",
                rincian_sv,
            )

    render_spacer(0.6)
    c_cm, c_rep = st.columns([1.0, 1.2], gap="medium")
    with c_cm:
        with st.container(border=True, height=385):
            render_card_title("Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred, labels=LABEL_ORDER)
            fig, ax = plt.subplots(figsize=(5.0, 2.7))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Greys",
                xticklabels=LABEL_ORDER,
                yticklabels=LABEL_ORDER,
                cbar=False,
                linewidths=0.6,
                linecolor="#D1D5DB",
                ax=ax,
            )
            ax.set_xlabel("Prediksi")
            ax.set_ylabel("Aktual")
            fig.subplots_adjust(left=0.18, right=0.96, top=0.94, bottom=0.20)
            st.pyplot(fig)
            plt.close(fig)

    with c_rep:
        with st.container(border=True, height=385):
            render_card_title("Classification Report")
            rep_dict = classification_report(
                y_test, y_pred, labels=LABEL_ORDER, output_dict=True, zero_division=0
            )
            rep_df = pd.DataFrame(rep_dict).T.reset_index().rename(columns={"index": "Kelas"})
            rep_df = rep_df[rep_df["Kelas"].isin(LABEL_ORDER + ["macro avg"])]
            rep_df["Kelas"] = rep_df["Kelas"].replace({"macro avg": "Macro Avg"})
            st.dataframe(
                rep_df.rename(columns={
                    "precision": "Precision",
                    "recall": "Recall",
                    "f1-score": "F1-Score",
                    "support": "Support",
                }).round(2),
                hide_index=True,
            )

# --- HALAMAN 3: INSIGHT & DATA ---
elif halaman == "3. Insight & Data":
    render_page_header(
        "Insight & Dataset Ulasan",
        "Sebaran label, kata pemicu terkuat per kelas, dan tabel dataset",
    )

    with st.container(border=True):
        render_card_title("Distribusi Label pada Dataset")
        hitung = df["label"].value_counts().reindex(LABEL_ORDER, fill_value=0)
        fig_dist, ax_dist = plt.subplots(figsize=(11.0, 1.85))
        ax_dist.bar(hitung.index, hitung.values, color=[WARNA_BAR[k] for k in hitung.index], width=0.35)
        ax_dist.spines["top"].set_visible(False)
        ax_dist.spines["right"].set_visible(False)
        ax_dist.set_ylabel("Jumlah Ulasan", fontsize=9)
        ax_dist.set_ylim(0, max(hitung.values) + 8)
        for idx, val in enumerate(hitung.values):
            ax_dist.text(idx, val + 1.0, str(int(val)), ha="center", va="bottom", fontweight="bold", fontsize=9)
        fig_dist.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.20)
        st.pyplot(fig_dist)
        plt.close(fig_dist)

    render_spacer(0.6)
    df_valid = df[(df["teks_bersih"].str.strip() != "") & (df["label"].isin(LABEL_ORDER))].copy()
    vec_all = ambil_vectorizer_dasar(pipeline)
    X_all = vec_all.fit_transform(df_valid["teks_bersih"])
    fitur = vec_all.get_feature_names_out()
    ovr = OneVsRestClassifier(SVC(kernel="linear", C=1.0, random_state=42))
    ovr.fit(X_all, df_valid["label"])
    kelas_ovr = list(ovr.classes_)

    cols = st.columns(3, gap="medium")
    for col, kelas in zip(cols, LABEL_ORDER):
        with col:
            with st.container(border=True):
                render_card_title(f"Kata Pemicu {kelas}")
                if kelas in kelas_ovr:
                    idx_k = kelas_ovr.index(kelas)
                    est = ovr.estimators_[idx_k]
                    coef = est.coef_.toarray().ravel() if hasattr(est.coef_, "toarray") else np.asarray(est.coef_).ravel()
                    top_idx = [i for i in np.argsort(coef)[::-1] if coef[i] > 0][:8]
                    if top_idx:
                        kata_top = [fitur[i] for i in top_idx][::-1]
                        bobot_top = [coef[i] for i in top_idx][::-1]
                        fig_k, ax_k = plt.subplots(figsize=(4.2, 2.9))
                        ax_k.barh(kata_top, bobot_top, color=WARNA_BAR[kelas])
                        ax_k.spines["top"].set_visible(False)
                        ax_k.spines["right"].set_visible(False)
                        ax_k.set_xlabel("Bobot SVM", fontsize=8)
                        ax_k.tick_params(labelsize=8)
                        fig_k.subplots_adjust(left=0.35, right=0.95, top=0.94, bottom=0.20)
                        st.pyplot(fig_k)
                        plt.close(fig_k)

    render_spacer(0.6)
    with st.container(border=True):
        render_card_title("Tabel Dataset Ulasan")
        f1_col, f2_col = st.columns([2.2, 1.0])
        cari = f1_col.text_input("Cari kata dalam ulasan", placeholder="Misal: kopi, wifi, lama...")
        pilih_label = f2_col.selectbox("Filter Label", ["Semua"] + LABEL_ORDER)

        df_tampil = df[["ulasan", "teks_bersih", "label"]].copy()
        if pilih_label != "Semua":
            df_tampil = df_tampil[df_tampil["label"] == pilih_label]
        if cari.strip():
            df_tampil = df_tampil[
                df_tampil["ulasan"].str.contains(cari.strip(), case=False, na=False, regex=False)
            ]

        st.dataframe(
            df_tampil.rename(columns={
                "ulasan": "Ulasan",
                "teks_bersih": "Hasil Preprocessing",
                "label": "Label",
            }),
            hide_index=True,
        )
        st.caption(f"Menampilkan {len(df_tampil)} dari {len(df)} ulasan.")
