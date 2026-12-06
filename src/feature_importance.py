
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import os

# Charger le modèle
model = joblib.load("models/random_forest.pkl")

# Récupérer les noms des caractéristiques
train = pd.read_csv(
    "data/gold/clean_split/train.csv",
    nrows=1
)

features = train.drop(columns=["label"]).columns

# Calculer l'importance
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== IMPORTANCE DES CARACTERISTIQUES ==========")
print(importance.to_string(index=False))

# Afficher les 15 premières caractéristiques
top_features = importance.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Caractéristiques")
plt.title("Top 15 - Feature Importance Random Forest")

plt.tight_layout()

os.makedirs("logs", exist_ok=True)

plt.savefig("logs/feature_importance.png")
plt.show()
