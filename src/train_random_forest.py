
import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =====================================
# 1. CHARGEMENT DES DONNEES
# =====================================

print("Chargement des données...")

train = pd.read_csv("data/gold/clean_split/train.csv")
test = pd.read_csv("data/gold/clean_split/test.csv")

X_train = train.drop(columns=["label"])
y_train = train["label"]

X_test = test.drop(columns=["label"])
y_test = test["label"]

print("Train :", X_train.shape)
print("Test :", X_test.shape)

# =====================================
# 2. CREATION DU MODELE
# =====================================

print("\nCréation du modèle Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

# =====================================
# 3. ENTRAINEMENT
# =====================================

print("\nEntraînement du modèle...")

model.fit(X_train, y_train)

print("Entraînement terminé !")

# =====================================
# 4. PREDICTION
# =====================================

print("\nPrédiction sur les données Test...")

y_pred = model.predict(X_test)

# =====================================
# 5. EVALUATION
# =====================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, pos_label="ATTACK"
)

recall = recall_score(
    y_test, y_pred, pos_label="ATTACK"
)

f1 = f1_score(
    y_test, y_pred, pos_label="ATTACK"
)

print("\n========== RESULTATS RANDOM FOREST ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")

print("\nRapport de classification :")
print(classification_report(y_test, y_pred))

# =====================================
# 6. MATRICE DE CONFUSION
# =====================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["BENIGN", "ATTACK"]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["BENIGN", "ATTACK"],
    yticklabels=["BENIGN", "ATTACK"]
)

plt.xlabel("Prédictions")
plt.ylabel("Valeurs réelles")
plt.title("Matrice de confusion - Random Forest")

os.makedirs("logs", exist_ok=True)

plt.savefig("logs/random_forest_confusion_matrix.png")
plt.show()

# =====================================
# 7. SAUVEGARDE DU MODELE
# =====================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/random_forest.pkl"
)

print("\nModèle sauvegardé : models/random_forest.pkl")
print("Matrice sauvegardée : logs/random_forest_confusion_matrix.png")
