
import pandas as pd
from pandas.util import hash_pandas_object

print("Chargement des datasets...")

train = pd.read_csv("data/gold/group_split/train.csv")
test = pd.read_csv("data/gold/group_split/test.csv")

# Exclure les colonnes qui ne sont pas des caractéristiques
excluded = ["label", "source_file", "Number", "AVG"]

features = [
    col for col in train.columns
    if col not in excluded
]

print("Nombre de caractéristiques :", len(features))

# Calculer une empreinte pour chaque observation
train_hash = hash_pandas_object(
    train[features],
    index=False
)

test_hash = hash_pandas_object(
    test[features],
    index=False
)

# Comparaison des empreintes
train_set = set(train_hash)
test_set = set(test_hash)

overlap = train_set.intersection(test_set)

print("\n========== VERIFICATION DES DOUBLONS ==========")

print("Observations Train :", len(train))
print("Observations Test :", len(test))

print(
    "Observations identiques entre Train et Test :",
    len(overlap)
)

print("\nVérification des labels des observations communes...")

train_map = pd.DataFrame({
    "hash": train_hash,
    "label": train["label"]
})

test_map = pd.DataFrame({
    "hash": test_hash,
    "label": test["label"]
})

common = train_map.merge(
    test_map,
    on="hash",
    suffixes=("_train", "_test")
)

conflicts = (
    common["label_train"] != common["label_test"]
).sum()

print("Conflits de labels :", conflicts)

print("\nVérification terminée.")
