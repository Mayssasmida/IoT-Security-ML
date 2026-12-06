import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# 1. Charger le modèle
model_path = BASE_DIR / "models/random_forest_group.pkl"
model = joblib.load(model_path)

print("Classes du modèle :", model.classes_)

# 2. Charger le dataset
csv_path = BASE_DIR / "data/gold/group_split/test.csv"
df = pd.read_csv(csv_path)

print("Dimensions du dataset :", df.shape)

# 3. Préparer les caractéristiques
excluded_columns = ["label", "source_file", "Number", "AVG"]

features = [
    col for col in df.columns
    if col not in excluded_columns
]

X = df[features]

# 4. Effectuer les prédictions
predictions = model.predict(X)

print("Exemples de prédictions brutes :", predictions[:10])

# 5. Convertir les résultats
df["prediction"] = predictions

# Si les classes sont numériques
if set(model.classes_) == {0, 1}:
    df["prediction"] = df["prediction"].map({
        0: "BENIGN",
        1: "ATTACK"
    })

# 6. Vérifier les résultats
if df["prediction"].isna().any():
    raise ValueError("Des prédictions NaN ont été détectées.")

# 7. Sauvegarder
output_path = BASE_DIR / "data/gold/predictions.csv"
df.to_csv(output_path, index=False)

# 8. Afficher les résultats
print("\n========== DÉTECTION DU TRAFIC IoT ==========")

print("\nRépartition des prédictions :")
print(df["prediction"].value_counts())

print("\nExemples :")
print(df[["prediction"]].head(10))

print("\nFichier sauvegardé :", output_path)