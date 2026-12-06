
import pandas as pd
import joblib

from pandas.util import hash_pandas_object
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("Chargement des données...")

train = pd.read_csv("data/gold/group_split/train.csv")
test = pd.read_csv("data/gold/group_split/test.csv")

# Colonnes qui ne doivent pas servir à la prédiction
excluded = ["label", "source_file", "Number", "AVG"]

features = [col for col in train.columns if col not in excluded]

# Calcul des empreintes des caractéristiques
train_hash = hash_pandas_object(
    train[features],
    index=False
)

test_hash = hash_pandas_object(
    test[features],
    index=False
)

# Retirer du test les observations déjà présentes dans Train
train_hash_set = set(train_hash)

mask_unique = ~test_hash.isin(train_hash_set)

test_unique = test.loc[mask_unique].copy()

print("\n========== NETTOYAGE DU TEST ==========")
print("Test initial :", len(test))
print("Observations retirées :", (~mask_unique).sum())
print("Test inédit :", len(test_unique))

print("\nRépartition du test inédit :")
print(test_unique["label"].value_counts())

# Préparer X et y
X_test = test_unique[features]
y_test = test_unique["label"]

# Charger le modèle déjà entraîné
print("\nChargement du modèle Random Forest...")

model = joblib.load("models/random_forest_group.pkl")

# Prédiction
y_pred = model.predict(X_test)

# Évaluation
print("\n========== EVALUATION SANS DOUBLONS ==========")

print("Accuracy :", accuracy_score(y_test, y_pred))

print(
    "Precision :",
    precision_score(y_test, y_pred, pos_label="ATTACK")
)

print(
    "Recall :",
    recall_score(y_test, y_pred, pos_label="ATTACK")
)

print(
    "F1-score :",
    f1_score(y_test, y_pred, pos_label="ATTACK")
)

print("\nRapport de classification :")
print(classification_report(y_test, y_pred))

print("\nMatrice de confusion :")
print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=["BENIGN", "ATTACK"]
    )
)

print("\nÉvaluation terminée.")
