
import pandas as pd

# ==========================================
# 1. CHARGEMENT DES DONNEES
# ==========================================

train = pd.read_csv("data/gold/group_split/train.csv")
test = pd.read_csv("data/gold/group_split/test.csv")

print("Données chargées avec succès.")
print("Train :", train.shape)
print("Test :", test.shape)


# ==========================================
# 2. SELECTION DES CARACTERISTIQUES
# ==========================================

excluded = ["label", "source_file", "Number", "AVG"]

features = [
    column for column in train.columns
    if column not in excluded
]

# Vérifier que les caractéristiques sont identiques
test_features = [
    column for column in test.columns
    if column not in excluded
]

assert features == test_features, (
    "Erreur : les caractéristiques de train et test sont différentes."
)

print("\nNombre de caractéristiques :", len(features))


# ==========================================
# 3. IDENTIFICATION DES DOUBLONS
# ==========================================

# Calculer les empreintes des lignes de train
train_hashes = set(
    pd.util.hash_pandas_object(
        train[features],
        index=False
    )
)

# Calculer les empreintes des lignes de test
test_hashes = pd.util.hash_pandas_object(
    test[features],
    index=False
)

# Identifier les lignes du test absentes du train
mask_unseen = ~test_hashes.isin(train_hashes)

clean_test = test.loc[mask_unseen].copy()

print("\n===== SUPPRESSION DU CHEVAUCHEMENT =====")
print("Test initial :", len(test))
print("Après exclusion des lignes présentes dans train :",
      len(clean_test))


# ==========================================
# 4. SUPPRESSION DES DOUBLONS INTERNES
# ==========================================

before = len(clean_test)

clean_test = clean_test.drop_duplicates(
    subset=features
)

after = len(clean_test)

print("\n===== DOUBLONS INTERNES =====")
print("Avant :", before)
print("Après :", after)
print("Doublons supprimés :", before - after)


# ==========================================
# 5. REPARTITION DES CLASSES
# ==========================================

print("\n===== REPARTITION DES CLASSES =====")

print(clean_test["label"].value_counts())

print("\nPourcentages :")

print(
    (clean_test["label"].value_counts(normalize=True) * 100)
    .round(2)
)


# ==========================================
# 6. VERIFICATION FINALE
# ==========================================

clean_hashes = set(
    pd.util.hash_pandas_object(
        clean_test[features],
        index=False
    )
)

common = train_hashes.intersection(clean_hashes)

print("\n===== VERIFICATION FINALE =====")
print("Caractéristiques communes train/test :", len(common))

print("Doublons internes restants :",
      clean_test.duplicated(subset=features).sum())


# ==========================================
# 7. ENREGISTREMENT
# ==========================================

output = "data/gold/group_split/test_unseen.csv"

clean_test.to_csv(output, index=False)

print("\nFichier enregistré avec succès :")
print(output)

print("\n===== AUDIT TERMINE =====")
