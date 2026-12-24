import math
import os
import time

import pandas as pd
import streamlit as st

from model import *

st.set_page_config(page_title="Proyeksi Sumber Daya Medis", layout="wide")
st.title("Proyeksi kebutuhan tempat tidur dan obat")

unggahan = st.sidebar.file_uploader("Dataset CSV", type="csv")
sumber = unggahan or ("healthcare_dataset.csv" if os.path.exists("healthcare_dataset.csv") else None)
if sumber is None:
    st.info("Unggah healthcare_dataset.csv lewat panel samping.")
    st.stop()


@st.cache_data
def muat(src):
    return siapkan(pd.read_csv(src))


try:
    data = muat(sumber)
except KeyError as e:
    st.error(f"Kolom {e} tidak ada di CSV ini.")
    st.stop()

kondisi = st.sidebar.selectbox("Kondisi medis", ["Semua"] + sorted(data["Medical Condition"].unique()))
if kondisi != "Semua":
    data = data[data["Medical Condition"] == kondisi]
bulanan = data.groupby("bulan").size()
n0, r_data, r2 = fit_eksponensial(bulanan)

t = st.sidebar.slider("Proyeksi ke depan (bulan)", 1, 60, 12)
okupansi = st.sidebar.slider("Target keterisian tempat tidur (%)", 50, 100, 85) / 100
dosis = st.sidebar.number_input("Asumsi unit obat per pasien per hari", 1, 20, 3)
pakai_skenario = st.sidebar.checkbox("Pakai laju skenario, bukan dari data")
r = st.sidebar.slider("Laju skenario (% per bulan)", -5.0, 10.0, 2.0, 0.5) / 100 if pakai_skenario else r_data

b = math.exp(r)
los = data["lama_rawat"].mean()
pasien = n0 * pangkat_cepat(b, t)[0]
bed = math.ceil(pasien * los / 30.44 / okupansi)   # Little's law

tab1, tab2, tab3 = st.tabs(["Proyeksi", "Kompleksitas", "Data"])

with tab1:
    a, c, d = st.columns(3)
    a.metric(f"Pasien masuk pada bulan ke-{t}", f"{pasien:,.0f}")
    c.metric("Tempat tidur dibutuhkan", f"{bed:,}")
    d.metric("Laju pertumbuhan per bulan", f"{r:.3%}")
    st.caption(f"R² tren data: {r2:.3f}. Rata-rata lama rawat: {los:.1f} hari.")
    if not pakai_skenario and r2 < 0.3:
        st.warning("R² rendah: jumlah pasien hampir datar atau acak, sehingga model "
                   "eksponensial kurang cocok. Anggap hasilnya sebagai simulasi.")

    awal = bulanan.index[0].to_timestamp()
    tanggal = pd.date_range(awal, periods=len(bulanan) + t, freq="MS")
    grafik = pd.DataFrame(index=tanggal)
    grafik["Aktual"] = list(bulanan) + [None] * t
    grafik["Proyeksi"] = [None] * len(bulanan) + [n0 * pangkat_cepat(b, i)[0] for i in range(1, t + 1)]
    st.line_chart(grafik)

    st.subheader(f"Kebutuhan obat selama {t} bulan")
    porsi = data["Medication"].value_counts(normalize=True)
    unit = total_cepat(n0, b, t) * los * dosis * porsi
    tabel = pd.DataFrame({"Porsi pasien (%)": (porsi * 100).round(1), "Perkiraan unit": unit.round().astype(int)})
    st.dataframe(tabel)
    st.download_button("Unduh tabel obat", tabel.to_csv(), "kebutuhan_obat.csv", "text/csv")

with tab2:
    st.write("Di sini n adalah jumlah periode yang dipangkatkan, bukan jumlah baris data.")
    hasil = []
    for n in [10, 100, 1_000, 10_000, 100_000, 1_000_000]:
        baris = {"n": n}
        for nama, f in [("naif", pangkat_naif), ("cepat", pangkat_cepat)]:
            mulai = time.perf_counter()
            _, ops = f(1.000001, n)     # basis kecil supaya tidak overflow
            baris[f"Perkalian {nama}"] = ops
            baris[f"Waktu {nama} (ms)"] = (time.perf_counter() - mulai) * 1000
        hasil.append(baris)
    hasil = pd.DataFrame(hasil).set_index("n")
    st.dataframe(hasil.style.format("{:.4f}", subset=[c for c in hasil if "Waktu" in c]))
    st.line_chart(hasil[["Perkalian naif", "Perkalian cepat"]].map(math.log10))
    st.caption("Grafik memakai log10 jumlah perkalian agar kedua garis terlihat.")
    st.markdown(f"""
| Langkah | Naif | Cepat |
|---|---|---|
| Hitung N(t) = N0·bᵗ | O(n) | O(log n) |
| Total pasien N(1)..N(t) | O(n) | O(log n), deret geometri |

Selisih hasil kedua metode untuk horizon {t} bulan:
`{abs(total_naif(n0, b, t) - total_cepat(n0, b, t)):.2e}` pasien.

Membaca CSV tetap O(baris), dan menggambar kurva per bulan tidak termasuk O(log n).
""")

with tab3:
    st.write(f"{len(data):,} baris setelah duplikat dan bulan tidak penuh dibuang.")
    st.bar_chart(data["Admission Type"].value_counts())
    st.dataframe(data.drop(columns=["Name", "Doctor", "bulan"]).head(200))
