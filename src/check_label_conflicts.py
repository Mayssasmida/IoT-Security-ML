
import pandas as pd

train = pd.read_csv("data/gold/clean_split/train.csv")
test = pd.read_csv("data/gold/clean_split/test.csv")

# Fusion des deux ensembles
df = pd.concat([train, test], ignore_index=True)

# Colonnes caractéristiques (sans label)
features = df.drop(columns=["label"])

# Identifiant des caractéristiques de chaque observation
df["feature_hash"] = pd.util.hash_pandas_object(
    features,
    index=False
)

# Vérifier les caractéristiques associées à plusieurs labels
label_counts = df.groupby("feature_hash")["label"].nunique()

conflicts = label_counts[label_counts > 1]

print("========== VERIFICATION DES LABELS ==========")
print("Nombre total d'observations :", len(df))
print("Nombre de groupes de caractéristiques ambigus :", len(conflicts))

print("\nRépartition des labels :")
print(df["label"].value_counts())

print("\nVérification terminée.")
