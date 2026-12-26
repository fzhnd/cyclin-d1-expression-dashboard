"""Pelatihan dan evaluasi: python train.py"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import (LeaveOneOut, RepeatedStratifiedKFold,
                                     cross_val_predict)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
TARGET = "Cyclin D1 kuat"
CATEGORY = {"-": 0, "+": 1, "++": 2}


def category_from_hpv(hpv):
    """Perkiraan batas kategori dari data: '-' sampai 4%, '+' 35-49%, '++' mulai 52%."""
    return 0 if hpv < 10 else 1 if hpv < 50 else 2


def load_data():
    d = pd.read_csv(HERE / "data.csv")
    return pd.DataFrame({
        "HPV": d["HPV positive (%)"],
        "Kategori": d["Category based on percentage"].map(CATEGORY),
        "Mutasi": (d["Mutation/wild oncogene"] == "Mutation").astype(int),
        "Onkogen": d["Oncogene mutation"].replace("-", "Tidak ada"),
        TARGET: (d["Immunoreactive Score (IRS) of Cyclin D1"] == 2).astype(int),
    })


def make_model(model, columns):
    num = [c for c in columns if c != "Onkogen"]
    parts = [("num", StandardScaler(), num)]
    if "Onkogen" in columns:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), ["Onkogen"]))
    return make_pipeline(ColumnTransformer(parts), model)


ALL = ["HPV", "Kategori", "Mutasi", "Onkogen"]
MODELS = {
    "Tebak kelas terbanyak": (["HPV"], DummyClassifier()),
    "Hanya mutasi (Mutasi, Onkogen)": (["Mutasi", "Onkogen"], LogisticRegression()),
    "Satu ambang HPV% (pohon 1 level)": (["HPV"], DecisionTreeClassifier(max_depth=1, random_state=0)),
    "Logistic Regression, HPV% saja": (["HPV"], LogisticRegression(class_weight="balanced")),
    "Logistic Regression, 4 fitur": (ALL, LogisticRegression(class_weight="balanced")),
    "SVC, 4 fitur": (ALL, SVC(probability=True, class_weight="balanced", random_state=0)),
    "Random Forest, 4 fitur": (ALL, RandomForestClassifier(200, random_state=0)),
}
FINAL = "Logistic Regression, 4 fitur"


def score(m, X, y, cv):
    rows = []
    for tr, te in cv.split(X, y):
        m.fit(X.iloc[tr], y.iloc[tr])
        p, yt = m.predict(X.iloc[te]), y.iloc[te].to_numpy()
        tp, tn = ((p == 1) & (yt == 1)).sum(), ((p == 0) & (yt == 0)).sum()
        fp, fn = ((p == 1) & (yt == 0)).sum(), ((p == 0) & (yt == 1)).sum()
        score_ = m.predict_proba(X.iloc[te])[:, 1]
        rows.append([(p == yt).mean(), tp / max(tp + fn, 1), tn / max(tn + fp, 1),
                     tp / (tp + fp) if tp + fp else 0.0,
                     roc_auc_score(yt, score_) if len(set(yt)) > 1 else np.nan])
    return np.nanmean(rows, axis=0), np.std([r[0] for r in rows])


def evaluate(df):
    X, y = df[ALL], df[TARGET]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=42)
    table = []
    for name, (cols, model) in MODELS.items():
        (acc, sens, spec, prec, auc), sd = score(make_model(model, cols), X, y, cv)
        table.append({"Model": name, "Akurasi": acc, "Simpangan baku": sd, "Sensitivitas": sens,
                      "Spesifisitas": spec, "Presisi": prec, "AUC": auc})
    final = make_model(MODELS[FINAL][1], MODELS[FINAL][0])
    loo = cross_val_predict(final, X, y, cv=LeaveOneOut())
    final.fit(X, y)
    coef = final[-1].coef_[0]
    names = list(final[0].get_feature_names_out())
    return {"table": pd.DataFrame(table), "model": final, "loo_pred": loo,
            "loo_confusion": confusion_matrix(y, loo), "loo_accuracy": (loo == y).mean(),
            "coef": pd.Series(coef, index=[n.split("__")[1] for n in names]).sort_values()}


if __name__ == "__main__":
    data = load_data()
    r = evaluate(data)
    print("Kelas:", data[TARGET].value_counts().to_dict())
    print(r["table"].round(3).to_string(index=False))
    print("LOO:", r["loo_accuracy"], r["loo_confusion"].tolist())
    print("Salah:", data.index[r["loo_pred"] != data[TARGET]].tolist())
    print(r["coef"].round(2).to_dict())
