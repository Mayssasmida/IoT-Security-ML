
import pandas as pd

# Charger les données
train = pd.read_csv("data/gold/group_split/train.csv")
test = pd.read_csv("data/gold/group_split/test.csv")

# Colonnes utilisées par les modèles
excluded = ["label", "source_file", "Number", "AVG"]

X_train = train.drop(columns=excluded, errors="ignore")
X_test = test.drop(columns=excluded, errors="ignore")

# Calculer une empreinte pour chaque ligne
hash_train = pd.util.hash_pandas_object(
    X_train, index=False
)

hash_test = pd.util.hash_pandas_object(
    X_test, index=False
)

# Associer chaque empreinte à son étiquette
train_data = pd.DataFrame({
    "hash": hash_train,
    "label_train": train["label"].values
})

test_data = pd.DataFrame({
    "hash": hash_test,
    "label_test": test["label"].values
})

# Nombre de lignes ayant une empreinte présente dans l'autre ensemble
train_hashes = set(hash_train)
test_hashes = set(hash_test)

shared = train_hashes.intersection(test_hashes)

print("===== CORRESPONDANCES =====")
print("Empreintes communes distinctes :", len(shared))
print(
    "Lignes train concernées :",
    hash_train.isin(shared).sum()
)
print(
    "Lignes test concernées :",
    hash_test.isin(shared).sum()
)

# Examiner les étiquettes pour chaque empreinte commune
train_labels = (
    train_data.groupby("hash")["label_train"]
    .agg(lambda x: set(x))
)

test_labels = (
    test_data.groupby("hash")["label_test"]
    .agg(lambda x: set(x))
)

same_label = 0
different_label = 0

for h in shared:
    labels_a = train_labels[h]
    labels_b = test_labels[h]

    if labels_a == labels_b:
        same_label += 1
    else:
        different_label += 1

print("\n===== COMPARAISON DES ETIQUETTES =====")
print("Empreintes avec mêmes ensembles de labels :", same_label)
print("Empreintes avec labels différents :", different_label)

# Rechercher les lignes dont les caractéristiques sont identiques
# mais qui possèdent des labels différents à l'intérieur de chaque ensemble
train_conflicts = train_data.groupby("hash")["label_train"].nunique()
test_conflicts = test_data.groupby("hash")["label_test"].nunique()

print("\n===== CONFLITS INTERNES =====")
print("Groupes contradictoires train :", (train_conflicts > 1).sum())
print("Groupes contradictoires test :", (test_conflicts > 1).sum())

print("\n===== FIN DE L'AUDIT DETAILLE =====")
