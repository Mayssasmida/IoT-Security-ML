import time
import joblib
import pandas as pd
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier

BASE_DIR = Path(__file__).resolve().parent.parent

# Chargement des données
train_df = pd.read_csv(
    BASE_DIR / "data/gold/group_split/train.csv"
)

test_df = pd.read_csv(
    BASE_DIR / "data/gold/group_split/test.csv"
)

excluded = ["label", "source_file", "Number", "AVG"]

features = [c for c in train_df.columns if c not in excluded]

X_train = train_df[features]
y_train = train_df["label"].map({"BENIGN": 0, "ATTACK": 1})

# Test inédit
train_keys = set(
    map(tuple, X_train.itertuples(index=False, name=None))
)

test_keys = test_df[features].apply(
    lambda row: tuple(row),
    axis=1
)

test_unique = test_df.loc[~test_keys.isin(train_keys)].copy()

X_test = test_unique[features]
y_test = test_unique["label"].map({"BENIGN": 0, "ATTACK": 1})

print("Train :", len(X_train))
print("Test inédit :", len(X_test))

# Modèles
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "LightGBM": LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbosity=-1
    )
}

results = []

for name, model in models.items():

    print(f"\n========== {name} ==========")

    # Temps d'entraînement
    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start

    # Temps de prédiction
    start = time.perf_counter()
    predictions = model.predict(X_test)
    prediction_time = time.perf_counter() - start

    # Métriques
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    # Sauvegarde temporaire pour mesurer la taille
    model_path = BASE_DIR / "models" / f"comparison_{name.replace(' ', '_')}.pkl"
    joblib.dump(model, model_path)

    size_mb = model_path.stat().st_size / (1024 * 1024)

    print("Temps entraînement :", round(training_time, 3), "secondes")
    print("Temps prédiction :", round(prediction_time, 3), "secondes")
    print("Accuracy :", accuracy)
    print("Precision :", precision)
    print("Recall :", recall)
    print("F1-score :", f1)
    print("Taille modèle :", round(size_mb, 3), "MB")

    results.append({
        "Modèle": name,
        "Temps entraînement (s)": round(training_time, 3),
        "Temps prédiction (s)": round(prediction_time, 3),
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "Taille (MB)": round(size_mb, 3)
    })

# Tableau final
comparison = pd.DataFrame(results)

print("\n========== COMPARAISON FINALE ==========")
print(comparison.to_string(index=False))

comparison.to_csv(
    BASE_DIR / "models/comparison_results.csv",
    index=False
)

print("\nRésultats sauvegardés dans models/comparison_results.csv")