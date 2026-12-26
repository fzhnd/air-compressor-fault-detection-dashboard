"""Ringkas folder data mentah untuk dashboard: python summarize.py <folder AirCompressor>"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from features import extract, preprocess, spectrum

root = Path(sys.argv[1] if len(sys.argv) > 1 else "AirCompressor")
rows, spectra, freq = [], {}, None
for path in sorted(root.rglob("*.dat")):
    label = path.relative_to(root).parts[0]
    raw = np.loadtxt(path)
    if len(raw) != 50_000:
        print("Dilewati (bukan 50.000 sampel):", path)
        continue
    clean = preprocess(raw)
    freq, mag = spectrum(clean)
    spectra[label] = spectra.get(label, 0) + mag
    numbers = re.findall(r"\d+", path.stem)
    rows.append({"label": label, "File": path.name, "no": int(numbers[-1]) if numbers else 0,
                 "Sampel": len(raw), "Rata_rata": raw.mean(), "RMS": np.sqrt(np.mean(raw ** 2)),
                 "Puncak": np.abs(raw).max(), **extract(clean)})

if not rows:
    sys.exit("Tidak ada file .dat yang cocok di folder itu.")
df = pd.DataFrame(rows).sort_values(["label", "no"])
Path("outputs").mkdir(exist_ok=True)
df.to_csv("outputs/summary.csv", index=False)
np.savez_compressed("outputs/spectra.npz", freq=freq.astype("float32"),
                    **{k: (v / (df.label == k).sum()).astype("float32") for k, v in spectra.items()})
print(f"Selesai: {len(df)} rekaman diringkas.")
