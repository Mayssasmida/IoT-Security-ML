
import pandas as pd

train_path = "data/gold/split/train.csv"
test_path = "data/gold/split/test.csv"

print("Chargement des datasets...")

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)

# Séparer les caractéristiques de la colonne cible
X_train = train.drop(columns=["label"])
X_test = test.drop(columns=["label"])

print("\n========== DOUBLONS INTERNES ==========")

print("Doublons dans Train :", X_train.duplicated().sum())
print("Doublons dans Test :", X_test.duplicated().sum())

print("\n========== DOUBLONS ENTRE TRAIN ET TEST ==========")

train_hash = pd.util.hash_pandas_object(
    X_train, index=False
)

test_hash = pd.util.hash_pandas_object(
    X_test, index=False
)

overlap = set(train_hash) & set(test_hash)

print("Observations identiques entre Train et Test :", len(overlap))

print("\nVérification terminée.")
