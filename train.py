"""Pelatihan dan evaluasi model.

python train.py                          # pakai outputs/features.csv
python train.py <folder AirCompressor>   # hitung ulang fitur dari data mentah
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from features import ALL, NAMES, extract, preprocess

# Fitur dan hyperparameter model awal (hasil RFECV dan GridSearchCV notebook asli)
BASE_FEATURES = [n for n in NAMES if n not in ("Spec_Flatness", "RMSF")]
BASE_PARAMS = dict(gamma=0, learning_rate=0.1, max_depth=5, n_estimators=200, subsample=0.8)


def evaluate(df):
    enc = LabelEncoder()
    y = enc.fit_transform(df.label)
    tr, te = train_test_split(df.index, test_size=0.2, random_state=42, stratify=y)
    base = XGBClassifier(**BASE_PARAMS, random_state=42).fit(df.loc[tr, BASE_FEATURES], y[tr])
    base_pred = base.predict(df.loc[te, BASE_FEATURES])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=5000))
    model.fit(df.loc[tr, ALL], y[tr])
    pred = model.predict(df.loc[te, ALL])
    late = df.groupby("label").no.rank(pct=True) > 0.8
    block = make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=5000))
    block.fit(df.loc[~late, ALL], y[~late])
    weight = np.abs(model[-1].coef_).mean(axis=0)
    return {
        "model": model, "classes": list(enc.classes_),
        "accuracy": accuracy_score(y[te], pred), "confusion": confusion_matrix(y[te], pred),
        "baseline_accuracy": accuracy_score(y[te], base_pred),
        "baseline_confusion": confusion_matrix(y[te], base_pred),
        "block_accuracy": accuracy_score(y[late], block.predict(df.loc[late, ALL])),
        "importance": pd.Series(weight, index=ALL).nlargest(15).sort_values(),
    }


def build_features(root):
    rows = []
    for path in sorted(root.rglob("*.dat")):
        rows.append({"label": path.relative_to(root).parts[0],
                     "no": int(re.findall(r"\d+", path.stem)[-1]),
                     **extract(preprocess(np.loadtxt(path)))})
    if not rows:
        sys.exit("Tidak ada file .dat di folder itu.")
    df = pd.DataFrame(rows).sort_values(["label", "no"])
    Path("outputs").mkdir(exist_ok=True)
    df.to_csv("outputs/features.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        build_features(Path(sys.argv[1]))
    r = evaluate(pd.read_csv("outputs/features.csv"))
    print(f"Model awal: {r['baseline_accuracy']:.2%}")
    print(f"Model baru: {r['accuracy']:.2%} (split berurutan {r['block_accuracy']:.2%})")
