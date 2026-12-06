
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# =====================================================
# 1. CHARGEMENT DES DONNEES
# =====================================================

print("\n========== CHARGEMENT DES DONNEES ==========")

df = pd.read_csv(
    "data/gold/group_split/test_unseen.csv"
)

X = df.drop(
    columns=["label", "source_file", "Number", "AVG"],
    errors="ignore"
)

y_true = df["label"].astype(str).str.upper()

print("Nombre de lignes :", len(df))
print("Nombre de caractéristiques :", X.shape[1])


# =====================================================
# 2. NORMALISATION DES CLASSES
# =====================================================

mapping = {
    0: "BENIGN",
    1: "ATTACK",
    "0": "BENIGN",
    "1": "ATTACK",
    "BENIGN": "BENIGN",
    "ATTACK": "ATTACK"
}


def normalize(values):
    result = pd.Series(values).reset_index(drop=True)
    result = result.map(mapping)

    if result.isna().any():
        raise ValueError("Classe inconnue détectée")

    return result


y_true = normalize(y_true)


# =====================================================
# 3. CHARGEMENT DES MODELES
# =====================================================

print("\n========== CHARGEMENT DES MODELES ==========")

models = {
    "Random Forest": joblib.load(
        "models/random_forest_group.pkl"
    ),
    "LightGBM": joblib.load(
        "models/lightgbm_group.pkl"
    )
}


# =====================================================
# 4. CARACTERISTIQUES A NEUTRALISER
# =====================================================

features_to_neutralize = [
    "TCP",
    "UDP",
    "ack_flag_number",
    "ack_count",
    "Header_Length",
    "Tot size"
]

print("\nCaractéristiques neutralisées :")
print(features_to_neutralize)


# =====================================================
# 5. EVALUATION DES MODELES
# =====================================================

results = []

for name, model in models.items():

    print("\n" + "=" * 50)
    print("MODELE :", name)
    print("=" * 50)

    X_model = X.copy()

    # Adapter les noms des colonnes pour LightGBM
    if name == "LightGBM":
        X_model.columns = [
            col.replace(" ", "_")
            for col in X_model.columns
        ]

    # Récupérer les caractéristiques attendues
    if hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)
    else:
        expected = list(model.booster_.feature_name())

    # Vérifier les caractéristiques manquantes
    missing = [
        col for col in expected
        if col not in X_model.columns
    ]

    if missing:
        raise ValueError(
            f"Colonnes manquantes pour {name} : {missing}"
        )

    X_model = X_model[expected].copy()

    # Neutraliser les six caractéristiques
    for feature in features_to_neutralize:

        if feature in X_model.columns:
            X_model[feature] = 0

    print("\nCaractéristiques neutralisées avec succès.")
    print("Nombre de caractéristiques :", X_model.shape[1])

    # Prédictions
    predictions = model.predict(X_model)

    y_pred = normalize(predictions)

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

    # Matrice de confusion
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=["BENIGN", "ATTACK"]
    )

    print("\n--- RESULTATS ---")
    print(f"Accuracy  : {accuracy:.6f}")
    print(f"Precision : {precision:.6f}")
    print(f"Recall    : {recall:.6f}")
    print(f"F1-score  : {f1:.6f}")

    print("\nMatrice de confusion :")

    print(pd.DataFrame(
        cm,
        index=["Réel BENIGN", "Réel ATTACK"],
        columns=["Prédit BENIGN", "Prédit ATTACK"]
    ))

    results.append({
        "Modele": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    })


# =====================================================
# 6. COMPARAISON FINALE
# =====================================================

print("\n========== COMPARAISON FINALE ==========")

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

results_df.to_csv(
    "models/comparison_without_tcp_udp.csv",
    index=False
)

print("\nRésultats enregistrés dans :")
print("models/comparison_without_tcp_udp.csv")

print("\n========== TEST TERMINE ==========")
