
import pandas as pd
import joblib
from pathlib import Path

import lightgbm
from lightgbm import LGBMClassifier

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =====================================
# 1. CHEMINS ET VERSIONS
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

train_path = BASE_DIR / "data/gold/group_split/train.csv"
test_path = BASE_DIR / "data/gold/group_split/test_unseen.csv"

print("LightGBM :", lightgbm.__version__)

# =====================================
# 2. CHARGEMENT DES DONNEES
# =====================================

print("\n========== CHARGEMENT DES DONNEES ==========")

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# =====================================
# 3. PREPARATION DES FEATURES
# =====================================

excluded_columns = [
    "label",
    "source_file",
    "Number",
    "AVG"
]

features = [
    col for col in train_df.columns
    if col not in excluded_columns
]

X_train = train_df[features].copy()
X_test = test_df[features].copy()

y_train = train_df["label"].map({
    "BENIGN": 0,
    "ATTACK": 1
})

y_test = test_df["label"].map({
    "BENIGN": 0,
    "ATTACK": 1
})

if y_train.isna().any() or y_test.isna().any():
    raise ValueError("Labels inconnus detectes.")

if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Les colonnes train/test ne correspondent pas.")

print("Train :", X_train.shape)
print("Test unseen :", X_test.shape)
print("Nombre de features :", len(features))

print("\nDistribution train :")
print(y_train.value_counts())

print("\nDistribution test :")
print(y_test.value_counts())

# =====================================
# 4. CREATION DU MODELE
# =====================================

print("\n========== CREATION DU MODELE ==========")

model = LGBMClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=-1,
    num_leaves=31,
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)

# =====================================
# 5. ENTRAINEMENT
# =====================================

print("\n========== ENTRAINEMENT ==========")

model.fit(X_train, y_train)

print("Entrainement termine !")

# =====================================
# 6. PREDICTION
# =====================================

print("\n========== PREDICTION ==========")

y_pred = model.predict(X_test)

# =====================================
# 7. EVALUATION
# =====================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    pos_label=1,
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    pos_label=1,
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    pos_label=1,
    zero_division=0
)

print("\n========== RESULTATS LIGHTGBM - TEST UNSEEN ==========")

print(f"Accuracy  : {accuracy:.6f}")
print(f"Precision : {precision:.6f}")
print(f"Recall    : {recall:.6f}")
print(f"F1-score  : {f1:.6f}")

print("\nRapport de classification :")

print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["BENIGN", "ATTACK"],
    zero_division=0
))

# =====================================
# 8. MATRICE DE CONFUSION
# =====================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print("\nMatrice de confusion :")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["BENIGN", "ATTACK"]
)

disp.plot(cmap="Blues")

plt.title("LightGBM - Test Unseen")
plt.tight_layout()

logs_dir = BASE_DIR / "logs"
logs_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    logs_dir / "lightgbm_unseen_confusion_matrix.png"
)

plt.close()

# =====================================
# 9. SAUVEGARDE DU MODELE
# =====================================

model_path = BASE_DIR / "models/lightgbm_group.pkl"
model_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model, model_path)

print("\nModele sauvegarde :", model_path)
print("Version LightGBM :", lightgbm.__version__)

print("\nExperimentation terminee.")
