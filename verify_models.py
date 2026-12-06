
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Charger les données
df = pd.read_csv("data/gold/group_split/test.csv")

# 2. Préparer les vraies classes sous forme de texte
y = df["label"].astype(str)

# 3. Préparer les caractéristiques
exclusions = ["label", "source_file", "Number", "AVG"]
X = df.drop(columns=exclusions)

# 4. Charger les modèles
rf = joblib.load("models/random_forest_group.pkl")
lgb = joblib.load("models/lightgbm_group.pkl")

# 5. Adapter les noms de colonnes pour LightGBM
X_lgb = X.copy()
X_lgb.columns = [c.replace(" ", "_") for c in X_lgb.columns]

# 6. Préparer les modèles
models = [
    ("RANDOM FOREST", rf, X),
    ("LIGHTGBM", lgb, X_lgb)
]

print("Nombre de données :", len(df))
print("\nRépartition des vraies classes :")
print(y.value_counts())

# 7. Évaluer les modèles
for name, model, data in models:

    predictions = model.predict(data)

    # Uniformiser les prédictions
    predictions = pd.Series(predictions).astype(str)

    # Convertir les classes numériques en texte si nécessaire
    predictions = predictions.replace({
        "0": "BENIGN",
        "1": "ATTACK"
    })

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    print("Accuracy :", accuracy_score(y, predictions))
    print("Precision :", precision_score(
        y, predictions, pos_label="ATTACK"
    ))
    print("Recall :", recall_score(
        y, predictions, pos_label="ATTACK"
    ))
    print("F1-score :", f1_score(
        y, predictions, pos_label="ATTACK"
    ))

    print("\nMatrice de confusion :")
    print(confusion_matrix(
        y, predictions,
        labels=["BENIGN", "ATTACK"]
    ))

    print("\nRapport de classification :")
    print(classification_report(
        y,
        predictions,
        labels=["BENIGN", "ATTACK"],
        target_names=["BENIGN", "ATTACK"],
        digits=6
    ))
