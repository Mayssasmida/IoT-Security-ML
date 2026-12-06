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

# Chargement
train_df = pd.read_csv(
    BASE_DIR / "data/gold/group_split/train.csv"
)

test_df = pd.read_csv(
    BASE_DIR / "data/gold/group_split/test.csv"
)

model = joblib.load(
    BASE_DIR / "models/lightgbm_group.pkl"
)

# Même sélection de caractéristiques que pendant l'entraînement
excluded_columns = ["label", "source_file", "Number", "AVG"]

features = [
    col for col in train_df.columns
    if col not in excluded_columns
]

# Identifier les observations déjà présentes dans Train
train_keys = set(
    map(tuple, train_df[features].itertuples(index=False, name=None))
)

test_keys = test_df[features].apply(
    lambda row: tuple(row),
    axis=1
)

# Garder uniquement les observations inédites
test_unique = test_df.loc[
    ~test_keys.isin(train_keys)
].copy()

print("========== TEST INÉDIT ==========")
print("Test initial :", len(test_df))
print("Observations supprimées :", len(test_df) - len(test_unique))
print("Test inédit :", len(test_unique))

print("\nRépartition des classes :")
print(test_unique["label"].value_counts())

# Préparation
X_test = test_unique[features]
y_test = test_unique["label"].map({
    "BENIGN": 0,
    "ATTACK": 1
})

# Prédiction
y_pred = model.predict(X_test)

# Évaluation
print("\n========== LIGHTGBM - TEST INÉDIT ==========")

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision :", precision_score(y_test, y_pred))
print("Recall :", recall_score(y_test, y_pred))
print("F1-score :", f1_score(y_test, y_pred))

print("\nRapport de classification :")
print(classification_report(
    y_test,
    y_pred,
    target_names=["BENIGN", "ATTACK"]
))

print("Matrice de confusion :")
print(confusion_matrix(y_test, y_pred))