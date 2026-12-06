
import pandas as pd

# Charger les deux ensembles
train = pd.read_csv("data/gold/group_split/train.csv")
test = pd.read_csv("data/gold/group_split/test.csv")

print("===== DIMENSIONS =====")
print("Train :", train.shape)
print("Test :", test.shape)

# 1. Vérifier les fichiers sources communs
if "source_file" in train.columns and "source_file" in test.columns:
    train_sources = set(train["source_file"].dropna().unique())
    test_sources = set(test["source_file"].dropna().unique())

    common_sources = train_sources.intersection(test_sources)

    print("\n===== FICHIERS SOURCES =====")
    print("Sources train :", len(train_sources))
    print("Sources test :", len(test_sources))
    print("Sources communes :", len(common_sources))

else:
    print("Colonne source_file absente")

# 2. Comparer les lignes à partir des caractéristiques
excluded = ["label", "source_file", "Number", "AVG"]

X_train = train.drop(columns=excluded, errors="ignore")
X_test = test.drop(columns=excluded, errors="ignore")

# Uniformiser les colonnes
X_test = X_test[X_train.columns]

train_hashes = set(
    pd.util.hash_pandas_object(X_train, index=False)
)

test_hashes = set(
    pd.util.hash_pandas_object(X_test, index=False)
)

common_rows = train_hashes.intersection(test_hashes)

print("\n===== LIGNES IDENTIQUES =====")
print("Lignes identiques entre train et test :", len(common_rows))

# 3. Vérifier les doublons internes
print("\n===== DOUBLONS INTERNES =====")
print("Doublons train :", X_train.duplicated().sum())
print("Doublons test :", X_test.duplicated().sum())

print("\n===== FIN DE L'AUDIT =====")
