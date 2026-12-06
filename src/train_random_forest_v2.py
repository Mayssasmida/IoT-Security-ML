
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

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

print("Chargement des données...")

train = pd.read_csv("data/gold/clean_split/train.csv")
test = pd.read_csv("data/gold/clean_split/test.csv")

# Retirer les caractéristiques suspectes ou redondantes
columns_to_drop = ["label", "Number", "AVG"]

X_train = train.drop(columns=columns_to_drop)
y_train = train["label"]

X_test = test.drop(columns=columns_to_drop)
y_test = test["label"]

print("Train :", X_train.shape)
print("Test :", X_test.shape)
print("Caractéristiques supprimées :", ["Number", "AVG"])

# Création du modèle
print("\nCréation du modèle Random Forest V2...")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

# Entraînement
print("\nEntraînement...")

model.fit(X_train, y_train)

print("Entraînement terminé.")

# Prédictions
y_pred = model.predict(X_test)

# Évaluation
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label="ATTACK")
recall = recall_score(y_test, y_pred, pos_label="ATTACK")
f1 = f1_score(y_test, y_pred, pos_label="ATTACK")

print("\n========== RANDOM FOREST V2 ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")

print("\nRapport de classification :")
print(classification_report(y_test, y_pred))

# Matrice de confusion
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
plt.title("Random Forest V2 - Sans Number et AVG")
plt.tight_layout()

os.makedirs("logs", exist_ok=True)
plt.savefig("logs/random_forest_v2_confusion_matrix.png")
plt.show()

# Sauvegarde du modèle
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/random_forest_v2.pkl"
)

print("\nModèle sauvegardé : models/random_forest_v2.pkl")
