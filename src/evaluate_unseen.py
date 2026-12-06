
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

# =====================================================
# 1. CHARGEMENT DU DATASET
# =====================================================

print("\n========== CHARGEMENT DES DONNEES ==========")

df = pd.read_csv("data/gold/group_split/test_unseen.csv")

print("Nombre de lignes :", len(df))
print("Distribution des classes :")
print(df["label"].value_counts())


# =====================================================
# 2. PREPARATION DES CARACTERISTIQUES
# =====================================================

excluded_columns = [
    "label",
    "source_file",
    "Number",
    "AVG"
]

X = df.drop(columns=excluded_columns, errors="ignore")

y_true = df["label"].astype(str).str.strip().str.upper()

print("\nNombre de caractéristiques :", X.shape[1])


# =====================================================
# 3. NORMALISATION DES ETIQUETTES
# =====================================================

mapping = {
    0: "BENIGN",
    1: "ATTACK",
    "0": "BENIGN",
    "1": "ATTACK",
    "BENIGN": "BENIGN",
    "ATTACK": "ATTACK"
}

def normalize_labels(values):
    result = pd.Series(values).reset_index(drop=True)

    result = result.map(mapping)

    if result.isna().any():
        unknown = pd.Series(values)[result.isna()].unique()
        raise ValueError(
            f"Classes inconnues détectées : {unknown}"
        )

    return result


y_true = normalize_labels(y_true)


# =====================================================
# 4. FONCTION D'EVALUATION
# =====================================================

def evaluate_model(model_name, model, X, y_true):

    print("\n" + "=" * 55)
    print(f" EVALUATION : {model_name}")
    print("=" * 55)

    # Préparation des colonnes pour LightGBM
    X_model = X.copy()

    if model_name == "LIGHTGBM":
        X_model.columns = [
            col.replace(" ", "_")
            for col in X_model.columns
        ]

    # Vérification des caractéristiques attendues
    if hasattr(model, "feature_names_in_"):
        expected_features = list(model.feature_names_in_)

        missing = [
            col for col in expected_features
            if col not in X_model.columns
        ]

        if missing:
            raise ValueError(
                f"Caractéristiques manquantes : {missing}"
            )

        X_model = X_model[expected_features]

    # Prédictions
    y_pred_raw = model.predict(X_model)

    # Uniformisation des classes
    y_pred = normalize_labels(y_pred_raw)

    # Vérification
    print("\nClasses réelles :", sorted(y_true.unique()))
    print("Classes prédites :", sorted(y_pred.unique()))

    # Calcul des métriques
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        pos_label="ATTACK",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label="ATTACK",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        pos_label="ATTACK",
        zero_division=0
    )

    # Affichage des résultats
    print("\n--- METRIQUES ---")

    print(f"Accuracy  : {accuracy:.6f}")
    print(f"Precision : {precision:.6f}")
    print(f"Recall    : {recall:.6f}")
    print(f"F1-score  : {f1:.6f}")

    print("\n--- MATRICE DE CONFUSION ---")

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=["BENIGN", "ATTACK"]
    )

    print(pd.DataFrame(
        cm,
        index=["Réel BENIGN", "Réel ATTACK"],
        columns=["Prédit BENIGN", "Prédit ATTACK"]
    ))

    print("\n--- RAPPORT DE CLASSIFICATION ---")

    print(classification_report(
        y_true,
        y_pred,
        labels=["BENIGN", "ATTACK"],
        zero_division=0
    ))

    return {
        "Modele": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    }


# =====================================================
# 5. CHARGEMENT DES MODELES
# =====================================================

print("\n========== CHARGEMENT DES MODELES ==========")

rf_model = joblib.load(
    "models/random_forest_group.pkl"
)

lgb_model = joblib.load(
    "models/lightgbm_group.pkl"
)

print("Random Forest chargé.")
print("LightGBM chargé.")


# =====================================================
# 6. EVALUATION DES DEUX MODELES
# =====================================================

results = []

results.append(
    evaluate_model(
        "RANDOM FOREST",
        rf_model,
        X,
        y_true
    )
)

results.append(
    evaluate_model(
        "LIGHTGBM",
        lgb_model,
        X,
        y_true
    )
)


# =====================================================
# 7. COMPARAISON FINALE
# =====================================================

print("\n" + "=" * 55)
print(" COMPARAISON FINALE DES MODELES")
print("=" * 55)

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

results_df.to_csv(
    "models/comparison_unseen.csv",
    index=False
)

print("\nRésultats enregistrés dans :")
print("models/comparison_unseen.csv")

print("\n========== EVALUATION TERMINEE ==========")
