
import pandas as pd
import joblib
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent.parent

# =====================================
# 1. CHARGEMENT DES DONNEES
# =====================================

print("========== CHARGEMENT ==========")

test = pd.read_csv(
    BASE_DIR / "data/gold/group_split/test_unseen.csv"
)

excluded = ["label", "source_file", "Number", "AVG"]

X_test = test.drop(columns=excluded, errors="ignore")
y_true = test["label"].astype(str).str.upper()

# =====================================
# 2. CHARGEMENT DES MODELES
# =====================================

rf = joblib.load(
    BASE_DIR / "models/random_forest_group.pkl"
)

lgbm = joblib.load(
    BASE_DIR / "models/lightgbm_group.pkl"
)

print("Random Forest charge.")
print("LightGBM charge.")
print("Nombre de lignes :", len(X_test))
print("Nombre de features :", X_test.shape[1])

# =====================================
# 3. FONCTION DE NORMALISATION
# =====================================

def normalize_predictions(predictions):

    mapping = {
        0: "BENIGN",
        1: "ATTACK",
        "0": "BENIGN",
        "1": "ATTACK",
        "BENIGN": "BENIGN",
        "ATTACK": "ATTACK"
    }

    result = pd.Series(predictions).map(mapping)

    if result.isna().any():
        raise ValueError("Prediction inconnue detectee.")

    return result

# =====================================
# 4. EVALUATION
# =====================================

def evaluate_model(model, name):

    predictions = model.predict(X_test)
    predictions = normalize_predictions(predictions)

    metrics = {
        "Modele": name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions,
            pos_label="ATTACK",
            zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions,
            pos_label="ATTACK",
            zero_division=0
        ),
        "F1_score": f1_score(
            y_true, predictions,
            pos_label="ATTACK",
            zero_division=0
        )
    }

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=["BENIGN", "ATTACK"]
    )

    print(f"\n========== {name.upper()} ==========")
    print(pd.Series(metrics).to_string())

    print("\nMatrice de confusion :")
    print(cm)

    print("\nRapport de classification :")
    print(classification_report(
        y_true,
        predictions,
        labels=["BENIGN", "ATTACK"],
        zero_division=0
    ))

    return metrics

# =====================================
# 5. COMPARAISON
# =====================================

results = []

results.append(
    evaluate_model(rf, "Random Forest")
)

results.append(
    evaluate_model(lgbm, "LightGBM")
)

comparison = pd.DataFrame(results)

# =====================================
# 6. SAUVEGARDE
# =====================================

output = BASE_DIR / "models/comparison_final_unseen.csv"

comparison.to_csv(output, index=False)

print("\n========== COMPARAISON FINALE ==========")
print(comparison.to_string(index=False))

print("\nResultats sauvegardes :", output)
