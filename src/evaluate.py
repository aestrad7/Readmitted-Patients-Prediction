"""Evaluación sin fuga de la readmisión < 30 días.

Particiona por paciente (patient_nbr) para que ningún paciente aparezca en train y
test a la vez. Reporta AUC-PR (average precision), AUC-ROC y recall, junto con la
línea base de prevalencia. Como contraste muestra la partición aleatoria por
encuentro (la del notebook original), que está contaminada.

Uso: python src/evaluate.py data/diabetic_data.csv [--folds 5]
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
from xgboost import XGBClassifier

# Alta por fallecimiento / hospicio: no pueden ser readmitidos.
EXCLUIR_ALTA = {11, 13, 14, 19, 20, 21}
DROP = ["encounter_id", "patient_nbr", "weight", "payer_code", "readmitted"]
IDS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]


def cargar(path):
    df = pd.read_csv(path, na_values="?", low_memory=False)
    df = df[~df["discharge_disposition_id"].isin(EXCLUIR_ALTA)].reset_index(drop=True)
    y = (df["readmitted"] == "<30").astype(int).to_numpy()
    groups = df["patient_nbr"].to_numpy()
    X = df.drop(columns=DROP)
    X[IDS] = X[IDS].astype(str)
    for c in X.select_dtypes(exclude="number"):
        X[c] = X[c].astype("category")  # categorías vistas en todo el dataset (sin usar y)
    return X, y, groups


def modelo(y_train):
    spw = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    return XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=spw, enable_categorical=True,
        tree_method="hist", n_jobs=4, random_state=42,
    )


def metricas(y_true, p):
    # umbral 0.5 sobre probabilidades con scale_pos_weight; recall de la clase positiva
    return {
        "prevalencia": y_true.mean(),
        "auc_pr": average_precision_score(y_true, p),
        "auc_roc": roc_auc_score(y_true, p),
        "recall@0.5": recall_score(y_true, p >= 0.5),
    }


def ajustar_eval(X, y, tr, te):
    m = modelo(y[tr]).fit(X.iloc[tr], y[tr])
    return metricas(y[te], m.predict_proba(X.iloc[te])[:, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    X, y, g = cargar(a.csv)
    print(f"filas={len(X)} pacientes={len(set(g))} prevalencia={y.mean():.4f}")

    filas = {}
    # 1) Contraste con fuga: aleatorio por encuentro
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)
    sol = len(set(g[tr]) & set(g[te]))
    filas["aleatorio por encuentro (CON fuga)"] = ajustar_eval(X, y, tr, te)
    print(f"pacientes compartidos train/test en split aleatorio: {sol}")

    # 2) Hold-out por paciente
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(X, y, g))
    assert not set(g[tr]) & set(g[te])
    filas["GroupShuffleSplit 80/20"] = ajustar_eval(X, y, tr, te)

    # 3) GroupKFold: media y desviación entre folds
    fk = [ajustar_eval(X, y, tr, te)
          for tr, te in GroupKFold(a.folds).split(X, y, g)]
    fk = pd.DataFrame(fk)
    filas[f"GroupKFold({a.folds}) media"] = fk.mean().to_dict()
    filas[f"GroupKFold({a.folds}) std"] = fk.std().to_dict()

    print(pd.DataFrame(filas).T.round(4).to_string())


if __name__ == "__main__":
    main()
