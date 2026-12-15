"""Exporte model.pkl, scaler.pkl et columns.pkl vers hf_space/model.json.

Le fichier JSON est lu par la page du Space Static, qui refait la prediction
du Random Forest en JavaScript.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd

SORTIE = "hf_space"
os.makedirs(SORTIE, exist_ok=True)

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
columns = list(joblib.load("columns.pkl"))
num_cols = list(scaler.feature_names_in_)


def arrondi(valeurs, n):
    return [round(float(v), n) for v in valeurs]


arbres = []
for estimateur in model.estimators_:
    t = estimateur.tree_
    arbres.append({
        "f": t.feature.tolist(),
        "t": arrondi(t.threshold, 6),
        "l": t.children_left.tolist(),
        "r": t.children_right.tolist(),
        "v": arrondi(t.value[:, 0, 0], 5),
    })


def predire(x):
    # sklearn compare des valeurs float32 a des seuils float64
    xs = [float(v) for v in x.astype(np.float32)]
    total = 0.0
    for a in arbres:
        i = 0
        while a["l"][i] != -1:
            i = a["l"][i] if xs[a["f"][i]] <= a["t"][i] else a["r"][i]
        total += a["v"][i]
    return total / len(arbres)


# Verification : le JSON doit donner les memes resultats que scikit-learn
rng = np.random.default_rng(0)
ecart = 0.0
for _ in range(50):
    x = rng.integers(0, 2, len(columns)).astype(float)
    for j, nom in enumerate(columns):
        if nom in num_cols:
            x[j] = rng.normal()
    attendu = model.predict(pd.DataFrame([x], columns=columns))[0]
    ecart = max(ecart, abs(attendu - predire(x)))
print("Ecart maximal avec scikit-learn :", ecart)
if ecart >= 1e-4:
    raise SystemExit("Export incorrect")

contenu = {
    "columns": columns,
    "num_cols": num_cols,
    "mean": arrondi(scaler.mean_, 8),
    "scale": arrondi(scaler.scale_, 8),
    "trees": arbres,
}
chemin = os.path.join(SORTIE, "model.json")
with open(chemin, "w", encoding="utf-8") as f:
    json.dump(contenu, f, separators=(",", ":"))

print(f"Fichier ecrit : {chemin} ({os.path.getsize(chemin) / 1e6:.1f} Mo)")
if "NUMERO" in columns:
    print("Attention : NUMERO fait partie des variables du modele.")
