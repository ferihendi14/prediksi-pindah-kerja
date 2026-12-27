"""Script training, evaluasi, dan hyperparameter tuning model bebas data leakage.

Jalankan script ini di komputer lokal atau Google Colab (tempat UAS_DS_BENGKOD.csv berada):
    python train_model.py --data UAS_DS_BENGKOD.csv --output model_terbaik.joblib
"""

from __future__ import annotations

import argparse
import joblib
import numpy as np
import pandas as pd

from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from transformers import DROP_COLS, TARGET_COL, IQRClipper, clean_dataset

RANDOM_STATE = 42


def make_onehot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def evaluate_predictions(nama: str, skenario: str, y_true, y_pred, y_proba=None) -> dict:
    row = {
        "Skenario": skenario,
        "Model": nama,
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1-score": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None:
        row["ROC-AUC"] = float(roc_auc_score(y_true, y_proba))
    return row


def build_feature_info(X: pd.DataFrame) -> dict:
    info = {}
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            valid = pd.to_numeric(X[col], errors="coerce").dropna()
            info[col] = {
                "tipe": "numerik",
                "nilai_min": float(valid.min()),
                "nilai_max": float(valid.max()),
                "nilai_default": float(valid.median()),
                "integer": bool(pd.api.types.is_integer_dtype(X[col])),
            }
        else:
            pilihan = sorted(X[col].dropna().astype(str).unique().tolist())
            info[col] = {
                "tipe": "kategori",
                "pilihan": pilihan,
            }
    return info


def main(data_path: str, output_path: str) -> None:
    print(f"Membaca dataset dari: {data_path}")
    raw_df = pd.read_csv(data_path)
    df = clean_dataset(raw_df)
    print(f"Ukuran dataset setelah pembersihan & deduplikasi: {df.shape}")

    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    X = df.drop(columns=[TARGET_COL] + cols_to_drop)
    y = df[TARGET_COL].astype(int)

    print(f"Kolom dibuang (ID / high-cardinality / leakage): {cols_to_drop}")
    print(f"Jumlah fitur aktif: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    kolom_num = X_train.select_dtypes(include=np.number).columns.tolist()
    kolom_cat = X_train.select_dtypes(exclude=np.number).columns.tolist()

    # Preprocessor lengkap (Median + IQRClipper + StandardScaler | Modus + OHE)
    preprocessor_full = ColumnTransformer(
        transformers=[
            (
                "numerik",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("outlier", IQRClipper(factor=1.5)),
                    ("scaler", StandardScaler()),
                ]),
                kolom_num,
            ),
            (
                "kategorikal",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", make_onehot_encoder()),
                ]),
                kolom_cat,
            ),
        ]
    )

    # Preprocessor minimum (Baseline tanpa outlier clipping & oversampling)
    preprocessor_base = ColumnTransformer(
        transformers=[
            ("numerik", SimpleImputer(strategy="median"), kolom_num),
            (
                "kategorikal",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", make_onehot_encoder()),
                ]),
                kolom_cat,
            ),
        ]
    )

    models_base = {
        "Decision Tree": Pipeline([
            ("preprocessing", clone(preprocessor_base)),
            ("model", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("preprocessing", clone(preprocessor_base)),
            ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "Voting Classifier": Pipeline([
            ("preprocessing", clone(preprocessor_base)),
            (
                "model",
                VotingClassifier(
                    estimators=[
                        ("logistic", LogisticRegression(max_iter=1000)),
                        ("decision_tree", DecisionTreeClassifier(random_state=RANDOM_STATE)),
                        ("random_forest", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
                    ],
                    voting="soft",
                ),
            ),
        ]),
    }

    models_prep = {
        "Decision Tree": ImbPipeline([
            ("preprocessing", clone(preprocessor_full)),
            ("oversampling", RandomOverSampler(random_state=RANDOM_STATE)),
            ("model", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ]),
        "Random Forest": ImbPipeline([
            ("preprocessing", clone(preprocessor_full)),
            ("oversampling", RandomOverSampler(random_state=RANDOM_STATE)),
            ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "Voting Classifier": ImbPipeline([
            ("preprocessing", clone(preprocessor_full)),
            ("oversampling", RandomOverSampler(random_state=RANDOM_STATE)),
            (
                "model",
                VotingClassifier(
                    estimators=[
                        ("logistic", LogisticRegression(max_iter=1000)),
                        ("decision_tree", DecisionTreeClassifier(random_state=RANDOM_STATE)),
                        ("random_forest", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
                    ],
                    voting="soft",
                ),
            ),
        ]),
    }

    hasil = []
    fitted = {}

    print("\n--- Evaluasi Baseline (tanpa leakage) ---")
    for nama, pipe in models_base.items():
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        row = evaluate_predictions(nama, "Baseline (Leak-Free)", y_test, pred, proba)
        hasil.append(row)
        fitted[(nama, "Baseline (Leak-Free)")] = pipe
        print(f"{nama:18s} | F1={row['F1-score']:.4f} | Acc={row['Accuracy']:.4f} | AUC={row['ROC-AUC']:.4f}")

    print("\n--- Evaluasi Preprocessing + Oversampling ---")
    for nama, pipe in models_prep.items():
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        row = evaluate_predictions(nama, "Preprocessing", y_test, pred, proba)
        hasil.append(row)
        fitted[(nama, "Preprocessing")] = pipe
        print(f"{nama:18s} | F1={row['F1-score']:.4f} | Acc={row['Accuracy']:.4f} | AUC={row['ROC-AUC']:.4f}")

    print("\n--- Hyperparameter Tuning ---")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    search_dt = RandomizedSearchCV(
        estimator=clone(models_prep["Decision Tree"]),
        param_distributions={
            "model__max_depth": [None, 5, 10, 15, 20],
            "model__min_samples_split": [2, 5, 10, 20],
            "model__min_samples_leaf": [1, 2, 4, 8],
            "model__criterion": ["gini", "entropy"],
        },
        n_iter=12,
        scoring="f1",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search_dt.fit(X_train, y_train)

    search_rf = RandomizedSearchCV(
        estimator=clone(models_prep["Random Forest"]),
        param_distributions={
            "model__n_estimators": [100, 150, 200],
            "model__max_depth": [8, 12, 16, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", "log2"],
        },
        n_iter=10,
        scoring="f1",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search_rf.fit(X_train, y_train)

    search_voting = RandomizedSearchCV(
        estimator=clone(models_prep["Voting Classifier"]),
        param_distributions={
            "model__voting": ["soft"],
            "model__weights": [None, [1, 1, 1], [2, 1, 2], [2, 1, 3]],
            "model__logistic__C": [0.1, 1.0, 5.0],
            "model__decision_tree__max_depth": [5, 10, 15],
            "model__random_forest__n_estimators": [100, 150],
            "model__random_forest__max_depth": [10, 15, None],
        },
        n_iter=8,
        scoring="f1",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search_voting.fit(X_train, y_train)

    for nama, search_obj in [
        ("Decision Tree", search_dt),
        ("Random Forest", search_rf),
        ("Voting Classifier", search_voting),
    ]:
        best_est = search_obj.best_estimator_
        pred = best_est.predict(X_test)
        proba = best_est.predict_proba(X_test)[:, 1]
        row = evaluate_predictions(nama, "Hyperparameter Tuning", y_test, pred, proba)
        hasil.append(row)
        fitted[(nama, "Hyperparameter Tuning")] = best_est
        print(f"{nama:18s} | F1={row['F1-score']:.4f} | Acc={row['Accuracy']:.4f} | AUC={row['ROC-AUC']:.4f}")

    df_hasil = pd.DataFrame(hasil).sort_values(by="F1-score", ascending=False).reset_index(drop=True)
    best_row = df_hasil.iloc[0]
    best_name = str(best_row["Model"])
    best_scenario = str(best_row["Skenario"])
    best_model = fitted[(best_name, best_scenario)]

    best_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, best_pred).tolist()

    # Hitung Permutation Importance pada model terbaik
    print("\nMenghitung permutation importance model terbaik...")
    perm = permutation_importance(
        best_model, X_test, y_test, n_repeats=5, random_state=RANDOM_STATE, scoring="f1", n_jobs=-1
    )
    df_importance = (
        pd.DataFrame({"Fitur": X_test.columns, "Importance": perm.importances_mean})
        .sort_values(by="Importance", ascending=False)
        .reset_index(drop=True)
    )

    bundle = {
        "model": best_model,
        "nama_model": best_name,
        "skenario": best_scenario,
        "fitur": X.columns.tolist(),
        "kolom_numerik": kolom_num,
        "kolom_kategorikal": kolom_cat,
        "informasi_fitur": build_feature_info(X_train),
        "target": TARGET_COL,
        "metrik": {
            "Accuracy": float(best_row["Accuracy"]),
            "Precision": float(best_row["Precision"]),
            "Recall": float(best_row["Recall"]),
            "F1-score": float(best_row["F1-score"]),
            "ROC-AUC": float(best_row.get("ROC-AUC", 0.0)),
        },
        "tabel_perbandingan": df_hasil.to_dict(orient="records"),
        "confusion_matrix": cm,
        "feature_importance": df_importance.to_dict(orient="records"),
        "jumlah_data_train": int(len(X_train)),
        "jumlah_data_test": int(len(X_test)),
        "distribusi_target": {
            "Tidak Ingin Pindah (0)": int((y == 0).sum()),
            "Ingin Pindah (1)": int((y == 1).sum()),
        },
    }

    joblib.dump(bundle, output_path, compress=3)
    print(f"\nMODEL TERBAIK: {best_name} ({best_scenario})")
    print(f"F1-score: {best_row['F1-score']:.4f} | Accuracy: {best_row['Accuracy']:.4f}")
    print(f"Bundle berhasil disimpan ke: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train dan simpan model terbaik prediksi pindah kerja.")
    parser.add_argument("--data", default="UAS_DS_BENGKOD.csv", help="Path file CSV dataset.")
    parser.add_argument("--output", default="model_terbaik.joblib", help="Path output bundle joblib.")
    args = parser.parse_args()
    main(args.data, args.output)