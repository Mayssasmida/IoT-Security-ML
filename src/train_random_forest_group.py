
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

print("Scikit-learn :", sklearn.__version__)

# =====================================
# 1. CHARGEMENT DES DONNEES
# =====================================

print("\n========== CHARGEMENT DES DONNEES ==========")

train = pd.read_csv("data/gold/group_split/train.csv")
test = pd.read_csv("data/gold/group_split/test_unseen.csv")

# =====================================
# 2. PREPARATION DES VARIABLES
# =====================================

columns_to_drop = [
    "label",
    "source_file",
    "Number",
    "AVG"
]

X_train = train.drop(columns=columns_to_drop, errors="ignore")
y_train = train["label"].astype(str).str.upper()

X_test = test.drop(columns=columns_to_drop, errors="ignore")
y_test = test["label"].astype(str).str.upper()

# Vérification des caractéristiques
if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Les colonnes train et test ne correspondent pas.")

print("Train :", X_train.shape)
print("Test unseen :", X_test.shape)
print("Nombre de caractéristiques :", X_train.shape[1])

print("\nDistribution train :")
print(y_train.value_counts())

print("\nDistribution test :")
print(y_test.value_counts())

# =====================================
# 3. CREATION DU MODELE
# =====================================

print("\n========== CREATION DU MODELE ==========")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

# =====================================
# 4. ENTRAINEMENT
# =====================================

print("\n========== ENTRAINEMENT ==========")

model.fit(X_train, y_train)

print("Entrainement termine !")

# =====================================
# 5. PREDICTION
# =====================================

print("\n========== PREDICTION ==========")

y_pred = model.predict(X_test)

# =====================================
# 6. EVALUATION
# =====================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    pos_label="ATTACK",
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    pos_label="ATTACK",
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    pos_label="ATTACK",
    zero_division=0
)

print("\n========== RANDOM FOREST - TEST UNSEEN ==========")

print(f"Accuracy  : {accuracy:.6f}")
print(f"Precision : {precision:.6f}")
print(f"Recall    : {recall:.6f}")
print(f"F1-score  : {f1:.6f}")

print("\nRapport de classification :")
print(classification_report(y_test, y_pred, zero_division=0))

# =====================================
# 7. MATRICE DE CONFUSION
# =====================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["BENIGN", "ATTACK"]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["BENIGN", "ATTACK"]
)

disp.plot(cmap="Blues")
plt.title("Random Forest - Test Unseen")
plt.tight_layout()

os.makedirs("logs", exist_ok=True)

plt.savefig(
    "logs/random_forest_unseen_confusion_matrix.png"
)

plt.close()

# =====================================
# 8. SAUVEGARDE DU MODELE
# =====================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/random_forest_group.pkl"
)

print("\nModele sauvegarde avec scikit-learn", sklearn.__version__)
print("Fichier : models/random_forest_group.pkl")

print("\nExperimentation terminee.")
