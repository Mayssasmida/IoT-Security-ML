
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ==================================================
# 1. Charger les données et les modèles
# ==================================================

TEST_PATH = "data/gold/group_split/test_unseen.csv"

RF_PATH = "models/random_forest_group.pkl"
LGBM_PATH = "models/lightgbm_group.pkl"

df = pd.read_csv(TEST_PATH)

y_true = df["label"].astype(str).str.upper()

excluded = ["label", "source_file", "Number", "AVG"]
X = df.drop(columns=excluded, errors="ignore")

rf = joblib.load(RF_PATH)
lgbm = joblib.load(LGBM_PATH)

# Caractéristiques à tester individuellement
features = [
    "TCP",
    "UDP",
    "ack_flag_number",
    "ack_count",
    "Header_Length",
    "Tot size"
]

# Correspondance des prédictions
mapping = {
    0: "BENIGN",
    1: "ATTACK",
    "0": "BENIGN",
    "1": "ATTACK",
    "BENIGN": "BENIGN",
    "ATTACK": "ATTACK"
}


def evaluate(model, X_test, model_name):
    """Calcule les métriques d'évaluation."""

    predictions = model.predict(X_test)

    predictions = pd.Series(predictions).map(mapping)

    return {
        "Modele": model_name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, pos_label="ATTACK",
            zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, pos_label="ATTACK",
            zero_division=0
        ),
        "F1_score": f1_score(
            y_true, predictions, pos_label="ATTACK",
            zero_division=0
        )
    }


# ==================================================
# 2. Préparer les données LightGBM
# ==================================================

X_lgbm = X.copy()
X_lgbm.columns = X_lgbm.columns.str.replace(" ", "_")

# ==================================================
# 3. Évaluation de référence
# ==================================================

results = []

print("\n========== RESULTATS DE REFERENCE ==========")

for model, data, name in [
    (rf, X, "Random Forest"),
    (lgbm, X_lgbm, "LightGBM")
]:
    result = evaluate(model, data, name)
    result["Caracteristique"] = "Aucune (baseline)"
    results.append(result)

    print(result)


# ==================================================
# 4. Tester chaque caractéristique séparément
# ==================================================

print("\n========== TEST INDIVIDUEL ==========")

for feature in features:

    print(f"\n--- Caracteristique testee : {feature} ---")

    # Random Forest
    X_rf_test = X.copy()
    X_rf_test[feature] = 0

    result_rf = evaluate(rf, X_rf_test, "Random Forest")
    result_rf["Caracteristique"] = feature
    results.append(result_rf)

    print(result_rf)

    # LightGBM
    X_lgbm_test = X_lgbm.copy()
    lgbm_feature = feature.replace(" ", "_")
    X_lgbm_test[lgbm_feature] = 0

    result_lgbm = evaluate(lgbm, X_lgbm_test, "LightGBM")
    result_lgbm["Caracteristique"] = feature
    results.append(result_lgbm)

    print(result_lgbm)


# ==================================================
# 5. Enregistrer les résultats
# ==================================================

results_df = pd.DataFrame(results)

columns = [
    "Caracteristique",
    "Modele",
    "Accuracy",
    "Precision",
    "Recall",
    "F1_score"
]

results_df = results_df[columns]

output_path = "models/individual_feature_ablation.csv"
results_df.to_csv(output_path, index=False)

print("\n========== TERMINE ==========")
print(f"Resultats enregistres dans : {output_path}")

print("\nTableau comparatif :")
print(results_df.to_string(index=False))
