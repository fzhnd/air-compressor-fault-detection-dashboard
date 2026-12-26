"""Analisis data dan deteksi kerusakan: python -m streamlit run app.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from features import ALL, FS, NAMES, extract, preprocess, spectrum
from train import evaluate

st.set_page_config(page_title="Deteksi Kerusakan Kompresor", layout="wide")
HERE = Path(__file__).resolve().parent


@st.cache_resource(show_spinner="Melatih model...")
def build_model():
    return evaluate(pd.read_csv(HERE / "outputs/features.csv"))


@st.cache_data
def load_summary():
    with np.load(HERE / "outputs/spectra.npz") as z:
        spectra = {k: z[k] for k in z.files}
    return pd.read_csv(HERE / "outputs/summary.csv"), spectra.pop("freq"), spectra


result = build_model()
model, classes = result["model"], result["classes"]
accuracy, cm = result["accuracy"], result["confusion"]
df, freq, spectra = load_summary()

st.sidebar.header("Kontrol dashboard")
pick = st.sidebar.multiselect("Kondisi untuk dianalisis", classes, classes)
max_hz = st.sidebar.slider("Frekuensi maksimum (Hz)", 1000, 25000, 12000, 1000)

st.title("Deteksi kerusakan kompresor udara")
view = df[df.label.isin(pick)]
if view.empty:
    st.info("Pilih minimal satu kondisi.")
    st.stop()

detect, summary, spec_tab, feature, model_tab = st.tabs(
    ["Deteksi", "Ringkasan data", "Spektrum", "Fitur", "Performa model"])

with detect:
    source = st.radio("Sumber sinyal", ["Contoh data uji", "Unggah file .dat"], horizontal=True)
    if source == "Contoh data uji":
        file = st.selectbox("Rekaman", sorted((HERE / "sample_data").glob("*.dat")),
                            format_func=lambda p: p.stem)
    else:
        file = st.file_uploader("Rekaman 50 kHz, satu angka per baris", type="dat")
    raw = None
    if file is not None:
        try:
            raw = np.loadtxt(file)
            if raw.ndim != 1 or len(raw) < 1000 or not np.isfinite(raw).all():
                raise ValueError
        except ValueError:
            raw = None
            st.error("File harus berisi minimal 1.000 angka, satu per baris.")
    if raw is not None:
        clean = preprocess(raw)
        X = pd.DataFrame([extract(clean)])[ALL]
        proba = model.predict_proba(X)[0]
        label = classes[int(proba.argmax())]
        a, b = st.columns(2)
        a.metric("Kondisi terdeteksi", label)
        b.metric("Skor model", f"{proba.max():.1%}")
        hasil = ("kompresor **sehat**" if label == "Healthy"
                 else f"ada indikasi kerusakan **{label}**")
        teks = f"Kesimpulan: menurut model, {hasil} (skor {proba.max():.1%})."
        if source == "Contoh data uji":
            asli = file.stem.rsplit("_", 1)[0]
            teks += (f" Prediksi **sesuai** dengan label ({asli})." if asli == label
                     else f" Prediksi **tidak sesuai** dengan label ({asli}), artinya model keliru.")
            benar = asli == label
        else:
            teks += " File unggahan tidak punya label, jadi benar tidaknya perlu dicek langsung."
            benar = True
        if proba.max() < 0.6:
            teks += " Skor model rendah, sebaiknya diperiksa ulang."
        tampil = st.success if label == "Healthy" and benar and proba.max() >= 0.6 else st.warning
        tampil(teks)
        if len(raw) != 50_000:
            st.warning("Model dilatih dengan rekaman 50.000 sampel. Prediksi ini kurang andal.")
        step = max(1, len(raw) // 5000)
        wave = pd.DataFrame({"Waktu (s)": np.arange(len(raw)) / FS,
                             "Mentah": raw, "Setelah filter": clean}).iloc[::step]
        st.plotly_chart(px.line(wave, x="Waktu (s)", y=["Mentah", "Setelah filter"],
                                title="Bentuk gelombang"))
        f, mag = spectrum(clean)
        st.plotly_chart(px.line(x=f[f <= max_hz], y=mag[f <= max_hz], title="Spektrum FFT",
                                labels={"x": "Frekuensi (Hz)", "y": "Magnitudo"}))
        st.plotly_chart(px.bar(x=classes, y=proba, title="Skor tiap kelas",
                               labels={"x": "Kondisi", "y": "Skor"}))

with summary:
    count = view.label.value_counts().sort_index()
    st.plotly_chart(px.bar(x=count.index, y=count.values, title="Jumlah rekaman per kondisi",
                           labels={"x": "Kondisi", "y": "Jumlah"}))
    st.dataframe(view.groupby("label")[["Sampel", "Rata_rata", "RMS", "Puncak"]].mean())
    st.download_button("Unduh tabel fitur (CSV)", view.to_csv(index=False),
                       "fitur_kompresor.csv", "text/csv")

with spec_tab:
    wide = pd.DataFrame({k: spectra[k] for k in pick if k in spectra},
                        index=pd.Index(freq, name="Frekuensi (Hz)"))
    st.plotly_chart(px.line(wide[wide.index <= max_hz], facet_col="variable", facet_col_wrap=2,
                            height=900, title="Spektrum rata-rata setelah filter",
                            labels={"value": "Magnitudo", "variable": "Kondisi"}))

with feature:
    name = st.selectbox("Fitur", NAMES)
    st.plotly_chart(px.box(view, x="label", y=name, color="label", labels={"label": "Kondisi"}))
    x = st.selectbox("Sumbu X", NAMES, index=NAMES.index("Median_Freq"))
    y = st.selectbox("Sumbu Y", NAMES, index=NAMES.index("Spec_Skew"))
    st.plotly_chart(px.scatter(view, x=x, y=y, color="label", hover_name="File"))
    st.plotly_chart(px.imshow(view[NAMES].corr(), title="Korelasi antar fitur", height=600,
                              color_continuous_scale="RdBu_r", zmin=-1, zmax=1))

with model_tab:
    x1, x2 = st.columns(2)
    x1.metric("Model awal: XGBoost, 11 fitur", f"{result['baseline_accuracy']:.1%}")
    x2.metric("Akurasi pada data uji", f"{accuracy:.1%}")
    st.caption("Model sekarang: Logistic Regression, 13 fitur ditambah energi 60 pita frekuensi.")
    st.info(f"Kesimpulan: model menebak benar {np.trace(cm)} dari {cm.sum()} rekaman uji. "
            "Data berasal dari satu rangkaian pengukuran, jadi angka ini belum membuktikan "
            "akurasi pada mesin lain. Hasil deteksi tetap perlu dikonfirmasi lebih lanjut.")
    for title, matrix in (("Sebelum", result["baseline_confusion"]), ("Sesudah", cm)):
        st.plotly_chart(px.imshow(matrix, x=classes, y=classes, text_auto=True,
                                  color_continuous_scale="Blues", title=f"{title} perbaikan",
                                  labels={"x": "Prediksi", "y": "Aktual"}))
    top = result["importance"]
    st.plotly_chart(px.bar(x=top.values, y=top.index, orientation="h",
                           title="15 fitur dengan bobot terbesar",
                           labels={"x": "Rata-rata bobot absolut", "y": "Fitur"}))
