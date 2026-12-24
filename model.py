"""Model pertumbuhan eksponensial: N(t) = N0 * b^t, dengan b = e^r."""
import numpy as np
import pandas as pd


def pangkat_naif(b, t):
    """O(t): kalikan b satu per satu. Mengembalikan (hasil, jumlah perkalian)."""
    hasil, ops = 1.0, 0
    for _ in range(t):
        hasil *= b
        ops += 1
    return hasil, ops


def pangkat_cepat(b, t):
    """O(log t): exponentiation by squaring."""
    hasil, ops = 1.0, 0
    while t > 0:
        if t & 1:              # bit terakhir t bernilai 1
            hasil *= b
            ops += 1
        t >>= 1
        if t:
            b *= b
            ops += 1
    return hasil, ops


def total_naif(n0, b, t):
    """O(t): jumlahkan N(1) + ... + N(t)."""
    total, suku = 0.0, n0
    for _ in range(t):
        suku *= b
        total += suku
    return total


def total_cepat(n0, b, t):
    """O(log t): rumus deret geometri + pangkat cepat."""
    if abs(b - 1) < 1e-12:
        return n0 * t
    return n0 * b * (pangkat_cepat(b, t)[0] - 1) / (b - 1)


def siapkan(df):
    df = df.drop_duplicates().copy()
    df["masuk"] = pd.to_datetime(df["Date of Admission"])
    keluar = pd.to_datetime(df["Discharge Date"])
    df["lama_rawat"] = (keluar - df["masuk"]).dt.days
    # Bulan pertama dan terakhir data tidak penuh, jadi dibuang agar tren tidak bias
    bulan = df["masuk"].dt.to_period("M")
    df = df[(bulan > bulan.min()) & (bulan < bulan.max())].copy()
    df["bulan"] = df["masuk"].dt.to_period("M")
    return df


def fit_eksponensial(bulanan):
    """Regresi linear pada ln(N): ln N = ln N0 + r*t. Kompleksitas O(m), m = jumlah bulan."""
    x = np.arange(len(bulanan))
    y = np.log(bulanan.to_numpy(dtype=float))
    r, ln_a = np.polyfit(x, y, 1)
    sisa = y - (ln_a + r * x)
    r2 = 1 - (sisa ** 2).sum() / ((y - y.mean()) ** 2).sum()
    n0 = np.exp(ln_a + r * x[-1])   # nilai tren pada bulan terakhir
    return float(n0), float(r), float(r2)
