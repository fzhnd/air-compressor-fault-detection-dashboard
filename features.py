"""Preprocessing sinyal dan ekstraksi 13 fitur domain frekuensi."""
import numpy as np
from scipy.signal import detrend, iirnotch, sosfiltfilt, butter, tf2sos
from scipy.stats import entropy, gmean

FS = 50_000  # sampling rate (Hz)
EPS = 1e-12
NAMES = ["Mean_Freq", "Spec_Std", "Spec_Skew", "Spec_Kurt", "Spec_Entropy",
         "Spec_Flatness", "Spec_Rolloff", "Peak_Freq", "Median_Freq", "RMSF",
         "Crest_Factor", "Max_High_Band", "Total_Energy"]
# Energi (skala log) tiap pita 200 Hz dari 0 sampai 12 kHz
BANDS = [f"Band_{a}_{a + 200}" for a in range(0, 12_000, 200)]
ALL = NAMES + BANDS


def preprocess(signal):
    """Buang offset DC, gangguan 50 Hz & 300 Hz, dan noise di atas 12 kHz."""
    x = detrend(signal)
    for f in (50, 300):
        x = sosfiltfilt(tf2sos(*iirnotch(f, Q=30, fs=FS)), x)
    return sosfiltfilt(butter(6, 12_000, fs=FS, btype="low", output="sos"), x)


def spectrum(signal):
    n = len(signal)
    mag = np.abs(np.fft.rfft(signal))[: n // 2]
    return np.fft.rfftfreq(n, 1 / FS)[: n // 2], mag


def extract(signal):
    f, mag = spectrum(signal)
    p = mag ** 2
    total = p.sum()
    q = p / (total + EPS)
    mean = np.sum(f * q)
    std = np.sqrt(np.sum((f - mean) ** 2 * q))
    cum = np.cumsum(p)
    high = p[f > 6000]
    bands = [np.log(p[(f >= a) & (f < a + 200)].sum() + EPS) for a in range(0, 12_000, 200)]
    return dict(zip(ALL, [
        mean, std,
        np.sum((f - mean) ** 3 * q) / (std ** 3 + EPS),
        np.sum((f - mean) ** 4 * q) / (std ** 4 + EPS),
        entropy(q),
        gmean(p + EPS) / (p.mean() + EPS),
        f[np.searchsorted(cum, 0.85 * (total + EPS))],
        f[np.argmax(p)],
        f[np.searchsorted(cum, 0.50 * (total + EPS))],
        np.sqrt(np.sum(f ** 2 * q)),
        p.max() / (p.mean() + EPS),
        high.max() if high.size else 0.0,
        total,
        *bands,
    ]))
